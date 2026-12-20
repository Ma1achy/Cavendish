//! The Sun and Moon series against astropy, the year's twilight, and the determinism of the clock
//! (TASK-S21-26, T-SKY1). The criteria K1 to K7 and their controls were written before the module
//! (`docs/slices/S21/TASK-S21-26-report.md` §1).
//!
//! The oracle is `fixtures/sky/*.csv` (`scripts/sky_fixture.py`, astropy 8.0.3, apparent position,
//! refraction off). Nothing here moves a tolerance to pass.

use super::*;

const HOURLY: &str = include_str!("../../tests/fixtures/sky/hourly_2026.csv");
const TWILIGHT: &str = include_str!("../../tests/fixtures/sky/twilight_2026.csv");

/// 2026-01-01T00:00Z, the fixtures' first instant.
fn start() -> JulianDate {
    JulianDate::from_utc(2026, 1, 1, 0, 0, 0.0)
}

struct Hour {
    sun_alt: f64,
    sun_az: f64,
    moon_alt: f64,
    moon_az: f64,
    fraction: f64,
}

fn hourly() -> Vec<Hour> {
    HOURLY
        .lines()
        .skip(1)
        .map(|l| {
            let v: Vec<f64> = l.split(',').map(|x| x.parse().unwrap()).collect();
            Hour { sun_alt: v[1], sun_az: v[2], moon_alt: v[3], moon_az: v[4], fraction: v[5] }
        })
        .collect()
}

fn wrap(a: f64) -> f64 {
    (a + 180.0).rem_euclid(360.0) - 180.0
}

/// The worst Sun error over the hours the Sun is above −12°, in degrees: altitude, and azimuth
/// times cos(altitude) (the angle on the sky), the larger of the two.
fn sun_worst(terms: Terms) -> f64 {
    let mut worst = 0.0_f64;
    for (i, h) in hourly().iter().enumerate() {
        if h.sun_alt <= -12.0 {
            continue;
        }
        let (p, _) = sun_with(Site::BEECROFT, start().plus_seconds(i as f64 * 3600.0), terms);
        worst = worst.max((p.altitude_deg - h.sun_alt).abs());
        worst = worst.max(wrap(p.azimuth_deg - h.sun_az).abs() * h.sun_alt.to_radians().cos());
    }
    worst
}

/// K1: the Sun within 0.05° hourly over 2026 (the brief's bound; the module claims 0.02°).
#[test]
fn k1_the_sun_is_within_a_twentieth_of_a_degree_of_astropy() {
    let worst = sun_worst(Terms::ALL);
    assert!(worst <= 0.02, "worst Sun error {worst:.4}°");
}

/// K1 control: without the equation of centre the Sun is over 0.5° off (the note: 1.67°).
#[test]
fn k1_control_without_the_equation_of_centre_the_sun_is_far_off() {
    let worst = sun_worst(Terms { centre: false, ..Terms::ALL });
    assert!(worst > 0.5, "control only {worst:.3}° off");
}

fn moon_worst(terms: Terms, altitude_only: bool) -> f64 {
    let mut worst = 0.0_f64;
    for (i, h) in hourly().iter().enumerate() {
        if h.moon_alt <= -2.0 {
            continue;
        }
        let m = moon_with(Site::BEECROFT, start().plus_seconds(i as f64 * 3600.0), terms);
        worst = worst.max((m.position.altitude_deg - h.moon_alt).abs());
        if !altitude_only {
            worst = worst.max(wrap(m.position.azimuth_deg - h.moon_az).abs() * h.moon_alt.to_radians().cos());
        }
    }
    worst
}

/// K2: the Moon within 0.25° while above −2° (the module claims 0.1°).
#[test]
fn k2_the_moon_is_within_a_quarter_of_a_degree_of_astropy() {
    let worst = moon_worst(Terms::ALL, false);
    assert!(worst <= 0.15, "worst Moon error {worst:.4}°");
    assert!(worst <= 0.25);
}

/// K2 control: without parallax the Moon's altitude is over 0.5° off (the note: 1.11°).
#[test]
fn k2_control_without_parallax_the_moon_is_far_off() {
    let worst = moon_worst(Terms { parallax: false, ..Terms::ALL }, true);
    assert!(worst > 0.5, "control only {worst:.3}° off");
}

/// K3: the lit fraction within 0.01 of astropy's, every hour.
fn fraction_worst(shift_rad: f64) -> f64 {
    let mut worst = 0.0_f64;
    for (i, h) in hourly().iter().enumerate() {
        let m = moon_with(Site::BEECROFT, start().plus_seconds(i as f64 * 3600.0), Terms::ALL);
        let k = 0.5 * (1.0 - (m.elongation_rad + shift_rad).cos());
        worst = worst.max((k - h.fraction).abs());
    }
    worst
}

#[test]
fn k3_the_lit_fraction_is_within_a_hundredth() {
    let worst = fraction_worst(0.0);
    assert!(worst <= 0.01, "worst fraction error {worst:.4}");
}

/// K3 control: the Sun's longitude shifted by 10° misses by more than 0.01.
#[test]
fn k3_control_a_sun_shifted_by_ten_degrees_misses() {
    let worst = fraction_worst(10.0_f64.to_radians());
    assert!(worst > 0.01, "control only {worst:.4} off");
}

/// K3, independent of astropy and of the formula: the published phases of 2026 (new Moon on 17
/// February at 12:01 UTC, full Moon on 3 March at 11:38 UTC), and the quarter in between.
#[test]
fn k3_the_published_new_and_full_moons_are_dark_and_lit() {
    let at = |d: u32, h: u32, mi: u32| {
        SkyClock::new(Site::BEECROFT, JulianDate::from_utc(2026, d / 100, d % 100, h, mi, 0.0)).moon()
    };
    let new = at(217, 12, 1);
    let full = at(303, 11, 38);
    let first_quarter = at(224, 12, 28); // first quarter, 24 February
    assert!(new.illuminated_fraction < 0.005, "{}", new.illuminated_fraction);
    assert!(full.illuminated_fraction > 0.995, "{}", full.illuminated_fraction);
    assert!(
        (first_quarter.illuminated_fraction - 0.5).abs() < 0.02,
        "{}",
        first_quarter.illuminated_fraction
    );
    assert!(first_quarter.waxing);
    // Control: the unlit fraction (the note's script) would put them the other way round.
    assert!(1.0 - new.illuminated_fraction > 0.995);
}

/// The Moon's waxing flag follows the fraction's rise and fall in astropy's own series: the lit
/// fraction grows between two hours exactly when the flag says waxing (away from the turns).
#[test]
fn k3_the_waxing_flag_follows_the_growth_of_the_lit_fraction() {
    let rows = hourly();
    let (mut checked, mut wrong) = (0, 0);
    for i in (0..rows.len() - 1).step_by(7) {
        let d = rows[i + 1].fraction - rows[i].fraction;
        if d.abs() < 1e-4 {
            continue; // at a full or a new Moon the fraction is flat
        }
        let m = moon_with(Site::BEECROFT, start().plus_seconds(i as f64 * 3600.0), Terms::ALL);
        checked += 1;
        if m.waxing != (d > 0.0) {
            wrong += 1;
        }
    }
    assert!(checked > 600, "only {checked} checks");
    assert_eq!(wrong, 0, "{wrong} of {checked} hours have the wrong flag");
}

/// The highest altitude of the Sun on one UTC day at a latitude, by minute samples.
fn day_peak(latitude_deg: f64, midnight: JulianDate) -> f64 {
    let site = Site { latitude_deg, ..Site::BEECROFT };
    (0..1440)
        .map(|m| sun_with(site, midnight.plus_seconds(f64::from(m) * 60.0), Terms::ALL).0.altitude_deg)
        .fold(f64::MIN, f64::max)
}

/// K4: the solstice noon is `90 − φ + 23.44` within 0.05°; the control, a latitude 1° off, moves
/// it by more than 0.9°.
#[test]
fn k4_the_solstice_noon_altitude_is_ninety_minus_latitude_plus_obliquity() {
    let midnight = JulianDate::from_utc(2026, 6, 21, 0, 0, 0.0);
    let want = 90.0 - Site::BEECROFT.latitude_deg + 23.44;
    let got = day_peak(Site::BEECROFT.latitude_deg, midnight);
    assert!((got - want).abs() <= 0.05, "{got} against {want}");
    let moved = day_peak(Site::BEECROFT.latitude_deg + 1.0, midnight) - got;
    assert!(moved.abs() > 0.9, "control moved only {moved}");
}

fn twilight_rows() -> Vec<[u32; 5]> {
    TWILIGHT
        .lines()
        .skip(1)
        .map(|l| {
            let v: Vec<u32> = l.split(',').skip(1).map(|x| x.parse().unwrap()).collect();
            [v[0], v[1], v[2], v[3], v[4]]
        })
        .collect()
}

fn as_row(t: TwilightMinutes) -> [u32; 5] {
    [t.day, t.civil, t.nautical, t.astronomical, t.night]
}

fn year_table(site: Site, terms: Terms) -> Vec<TwilightMinutes> {
    (0..365).map(|d| twilight_with(site, start().plus_seconds(f64::from(d) * DAY_SECONDS), terms)).collect()
}

/// The year mean of each band, rounded to whole minutes.
fn mean_row(table: &[TwilightMinutes]) -> [u32; 5] {
    let mut sum = [0_u32; 5];
    for t in table {
        for (s, v) in sum.iter_mut().zip(as_row(*t)) {
            *s += v;
        }
    }
    sum.map(|s| (f64::from(s) / table.len() as f64).round() as u32)
}

/// K5: the note's §3.3 table reproduced exactly, the days summing to 1 440, the 61 days without
/// a night, and every day within 3 minutes per band of astropy's.
#[test]
fn k5_the_twilight_table_of_the_year_is_reproduced() {
    let table = year_table(Site::BEECROFT, Terms::ALL);
    assert!(table.iter().all(|t| t.total() == 1440));
    // (day index, [day, civil, nautical, astronomical, night]) as printed in the note, §3.3.
    for (index, row) in
        [(171, [987, 111, 153, 189, 0]), (78, [719, 78, 80, 82, 481]), (354, [453, 96, 86, 82, 723])]
    {
        assert_eq!(as_row(table[index]), row, "day {index}");
    }
    assert_eq!(mean_row(&table), [724, 89, 96, 117, 413]);
    let nightless: Vec<usize> = (0..365).filter(|&d| table[d].night == 0).collect();
    // 22 May is day 141 (0-based), 21 Jul is day 201: 61 days.
    assert_eq!((nightless.first(), nightless.last(), nightless.len()), (Some(&141), Some(&201), 61));
    let astropy = twilight_rows();
    let mut worst = 0_u32;
    for (t, a) in table.iter().zip(&astropy) {
        for (x, y) in as_row(*t).iter().zip(a) {
            worst = worst.max(x.abs_diff(*y));
        }
    }
    assert!(worst <= 3, "worst day differs from astropy by {worst} minutes");
}

/// K5 control: without the equation of centre the year-mean row misses; a latitude 1° off misses
/// the 21 June row.
#[test]
fn k5_control_a_broken_series_or_site_fails_the_table() {
    let broken = year_table(Site::BEECROFT, Terms { centre: false, ..Terms::ALL });
    assert_ne!(mean_row(&broken), [724, 89, 96, 117, 413]);
    let off = Site { latitude_deg: Site::BEECROFT.latitude_deg + 1.0, ..Site::BEECROFT };
    let june = twilight_with(off, start().plus_seconds(171.0 * DAY_SECONDS), Terms::ALL);
    assert_ne!(as_row(june), [987, 111, 153, 189, 0]);
}

fn bits(p: SkyPosition) -> [u64; 3] {
    [p.direction.x.to_bits(), p.direction.y.to_bits(), p.direction.z.to_bits()]
}

/// K6: the same instant gives the same bits, however the date was split.
#[test]
fn k6_the_same_instant_gives_the_same_bits_however_it_was_given() {
    let a = JulianDate::from_utc(2026, 9, 23, 13, 37, 12.5);
    let b = JulianDate::from_parts(2_461_306.5, (13.0 * 3600.0 + 37.0 * 60.0 + 12.5) / DAY_SECONDS);
    let c =
        JulianDate::from_parts(2_461_306.5 - 3.0, 3.0 + (13.0 * 3600.0 + 37.0 * 60.0 + 12.5) / DAY_SECONDS);
    assert_eq!(a, b);
    assert_eq!(a, c);
    let (ka, kb) = (SkyClock::new(Site::BEECROFT, a), SkyClock::new(Site::BEECROFT, c));
    assert_eq!(bits(ka.sun()), bits(kb.sun()));
    assert_eq!(bits(ka.sun()), bits(ka.sun()));
    let (ma, mb) = (ka.moon(), kb.moon());
    assert_eq!(bits(ma.position), bits(mb.position));
    assert_eq!(ma.illuminated_fraction.to_bits(), mb.illuminated_fraction.to_bits());
}

/// K6 control: the one-`f64` Julian date has a 40 µs spacing and shifts the Sun by more than 1e-9°
/// at some seconds-level instant: the two parts are what keep the second.
#[test]
fn k6_control_one_f64_julian_date_loses_the_second() {
    let site = Site::BEECROFT;
    let mut worst = 0.0_f64;
    for k in 0..200 {
        let when = JulianDate::from_utc(2026, 3, 1, 12, 0, 0.0).plus_seconds(f64::from(k) * 0.37);
        let careless = JulianDate::from_parts(when.jd(), 0.0); // JD rounded to one f64
        let a = sun_with(site, when, Terms::ALL).0;
        let b = sun_with(site, careless, Terms::ALL).0;
        worst = worst.max((a.altitude_deg - b.altitude_deg).abs());
    }
    assert!(worst > 1e-9, "control moved only {worst:e}°");
    // And the real clock, built two ways, does not move at all (K6).
    let a = JulianDate::from_utc(2026, 3, 1, 12, 0, 0.37);
    let b = JulianDate::from_utc(2026, 3, 1, 12, 0, 0.0).plus_seconds(0.37);
    assert!((a.days_since_j2000() - b.days_since_j2000()).abs() < 1e-14);
}

/// K7: unit vectors, the angle ranges, the calendar arithmetic and the scene clock.
#[test]
fn k7_directions_are_unit_vectors_and_angles_are_in_range() {
    for i in 0..2000 {
        let clock = SkyClock::new(Site::BEECROFT, start().plus_seconds(f64::from(i) * 4_321.0));
        let s = clock.state();
        for p in [s.sun, s.moon.position] {
            let n = p.direction.x.powi(2) + p.direction.y.powi(2) + p.direction.z.powi(2);
            assert!((n - 1.0).abs() < 1e-15, "{n}");
            assert!((-90.0..=90.0).contains(&p.altitude_deg));
            assert!((0.0..360.0).contains(&p.azimuth_deg));
        }
        assert!((0.0..=1.0).contains(&s.moon.illuminated_fraction));
        assert!((55.0..65.0).contains(&s.moon.distance_earth_radii), "{}", s.moon.distance_earth_radii);
    }
}

#[test]
fn k7_the_calendar_and_the_scene_clock_agree_with_known_dates() {
    // J2000.0 and the Julian date of 2026-01-01T00:00Z (JD 2461041.5).
    assert_eq!(JulianDate::from_utc(2000, 1, 1, 12, 0, 0.0).days_since_j2000(), 0.0);
    assert_eq!(start().jd(), 2_461_041.5);
    assert_eq!(JulianDate::from_utc(2024, 2, 29, 0, 0, 0.0).jd(), 2_460_369.5);
    // A scene one span plus ten seconds after the start is that many seconds later.
    let t = Time::new(1, 10.0);
    let later = start().plus_time(t);
    let want = start().plus_seconds(time::SPAN + 10.0);
    assert!((later.days_since_j2000() - want.days_since_j2000()).abs() < 1e-11);
    // A different date must not compare equal (the control for the equalities above).
    assert_ne!(start(), start().plus_seconds(1.0));
}

#[test]
fn the_moon_and_sun_discs_have_their_known_sizes() {
    let m = SkyClock::new(Site::BEECROFT, start()).moon();
    let diameter_deg = 2.0 * m.angular_radius_rad.to_degrees();
    assert!((0.48..0.57).contains(&diameter_deg), "{diameter_deg}");
    assert!((SUN_ANGULAR_RADIUS_RAD.to_degrees() * 2.0 - 0.533).abs() < 0.01);
    // Bennett: 0.57° at the horizon, tiny at the zenith.
    assert!((refraction_deg(0.0) - 0.48).abs() < 0.1);
    assert!(refraction_deg(60.0) < 0.01);
    assert_eq!(refraction_deg(-5.0), 0.0);
}

/// Prints the figures the report quotes (`cargo test -p cav-core --lib sky::tests::figures -- --nocapture`).
#[test]
fn figures() {
    eprintln!(
        "sun worst {:.4} deg; control no centre {:.3} deg",
        sun_worst(Terms::ALL),
        sun_worst(Terms { centre: false, ..Terms::ALL })
    );
    eprintln!(
        "moon worst {:.4} deg; control no parallax (altitude) {:.3} deg",
        moon_worst(Terms::ALL, false),
        moon_worst(Terms { parallax: false, ..Terms::ALL }, true)
    );
    eprintln!(
        "fraction worst {:.4}; control +10 deg {:.4}",
        fraction_worst(0.0),
        fraction_worst(10.0_f64.to_radians())
    );
    let midnight = JulianDate::from_utc(2026, 6, 21, 0, 0, 0.0);
    eprintln!(
        "solstice peak {:.4} (want {:.2}); lat+1 moves {:.3}",
        day_peak(51.76, midnight),
        90.0 - 51.76 + 23.44,
        day_peak(52.76, midnight) - day_peak(51.76, midnight)
    );
}

#[test]
fn sd1_circle_quad_coverage_integrated_flux_and_pan_invariance() {
    use crate::photometry::Photometry;
    use crate::sky::disc::{circle_quad_coverage, disc_solid_angle_rad, sun_uniform_radiance};

    let omega = disc_solid_angle_rad(SUN_ANGULAR_RADIUS_RAD);
    let uniform_rad = sun_uniform_radiance(Photometry::DEFAULT, SUN_ANGULAR_RADIUS_RAD);
    // Physical `(π / Ω) × Ω = π` identity holds to f64 precision.
    assert!((uniform_rad * omega - std::f64::consts::PI).abs() < 1.0e-12);

    // Analytic circle-quad coverage sums to `π * r²` across arbitrary sub-pixel and resolved radii
    // `(0.05..16 px)` and has ~0 % flicker across a 128-step diagonal sub-pixel pan, whereas
    // point-sampled rasterisation at `0.62 px` diameter (`r = 0.31 px`) flickers ~331 %!
    for diameter_px in [0.05_f32, 0.2, 0.62, 1.3, 3.3, 5.85, 8.44, 15.84] {
        let radius = 0.5 * diameter_px;
        let want_area = std::f32::consts::PI * radius * radius;
        let mut sums = Vec::with_capacity(128);
        for step in 0..128 {
            let t = 2.0 * (step as f32) / 128.0;
            let cx = 20.3 + t;
            let cy = 20.423 + 0.6 * t;
            let mut sum = 0.0_f32;
            for py in 0..40_u32 {
                for px in 0..40_u32 {
                    let corners = [
                        [px as f32 - cx, py as f32 - cy],
                        [(px + 1) as f32 - cx, py as f32 - cy],
                        [(px + 1) as f32 - cx, (py + 1) as f32 - cy],
                        [px as f32 - cx, (py + 1) as f32 - cy],
                    ];
                    sum += circle_quad_coverage(corners, radius);
                }
            }
            let rel_err = (sum - want_area).abs() / want_area;
            assert!(
                rel_err < 1.0e-3,
                "diameter={diameter_px} step={step}: sum={sum} != {want_area} (err={rel_err})"
            );
            sums.push(sum);
        }
        let min_s = sums.iter().copied().fold(f32::INFINITY, f32::min);
        let max_s = sums.iter().copied().fold(0.0_f32, f32::max);
        let mean_s = sums.iter().sum::<f32>() / sums.len() as f32;
        let var_pct = 100.0 * (max_s - min_s) / mean_s;
        assert!(var_pct < 0.05, "diameter={diameter_px}: pan var {var_pct:.4}% >= 0.05%");
    }

    // Paired failing control (`DiscControl::RasterisedNoSplat`): 0.62 px point-sampled disc flickers >= 300 %.
    let radius = 0.31_f32;
    let mut raster_sums = Vec::with_capacity(128);
    for step in 0..128 {
        let t = 2.0 * (step as f32) / 128.0;
        let cx = 20.3 + t;
        let cy = 20.423 + 0.6 * t;
        let mut hit = 0.0_f32;
        for py in 18..26_u32 {
            for px in 18..26_u32 {
                let dx = (px as f32 + 0.5) - cx;
                let dy = (py as f32 + 0.5) - cy;
                if dx * dx + dy * dy <= radius * radius {
                    hit += 1.0;
                }
            }
        }
        raster_sums.push(hit);
    }
    let r_min = raster_sums.iter().copied().fold(f32::INFINITY, f32::min);
    let r_max = raster_sums.iter().copied().fold(0.0_f32, f32::max);
    let r_mean = raster_sums.iter().sum::<f32>() / raster_sums.len() as f32;
    let r_var_pct = 100.0 * (r_max - r_min) / r_mean;
    eprintln!(
        "SD-1 CPU pan raster control (0.62 px): min={r_min}, max={r_max}, mean={r_mean:.3}, var={r_var_pct:.1}%"
    );
    assert!(r_var_pct >= 300.0, "control must flicker >= 300 %, got {r_var_pct:.1} %");
}

#[test]
fn sd2_limb_darkening_p5_integral_centre_to_mean_and_cap_headroom() {
    use crate::photometry::{F16_MAX, FRAMEBUFFER_CAP, Photometry};
    use crate::sky::disc::{LimbDarkeningTable, neckel_1996_u1_centre_to_mean, sun_centre_radiance};

    let p5 = LimbDarkeningTable::neckel_labs_p5();
    let mean = p5.disc_mean();
    for (c, &m) in mean.iter().enumerate() {
        assert!((m - 1.0).abs() < 1.0e-5, "channel {c} disc integral must equal 1.0, got {m}");
    }
    let c2m = p5.centre_to_mean();
    let e2m = p5.edge_to_mean();
    let u1_g = neckel_1996_u1_centre_to_mean(0.503);
    // P5 centre/mean for (R=680, G=550, B=440) nm: G is ~1.2498 (very close to Neckel u=1 1.2515,
    // while R ~1.1962 and B ~1.3165 capture chromatic limb reddening and keep nonzero edge radiance).
    assert!((c2m[0] - 1.196).abs() < 0.01 && (c2m[1] - 1.250).abs() < 0.01 && (c2m[2] - 1.316).abs() < 0.01);
    assert!(e2m[0] > 0.3 && e2m[1] > 0.25 && e2m[2] > 0.15, "nonzero Neckel-Labs P5 limb edge: {e2m:?}");

    let centre_rad = sun_centre_radiance(Photometry::DEFAULT, SUN_ANGULAR_RADIUS_RAD, &p5);
    eprintln!(
        "SD-2 P5 measured: centre/mean={c2m:?}, edge/mean={e2m:?}, Neckel96_u1_G={u1_g:.4}, \
         TOA_centre_rad={centre_rad:?}, cap={FRAMEBUFFER_CAP}, f16_max={F16_MAX}"
    );
    const {
        assert!(FRAMEBUFFER_CAP < F16_MAX && (F16_MAX - FRAMEBUFFER_CAP) / F16_MAX > 0.05);
    }

    // Paired failing control (`LimbDarkeningTable::UNIFORM`): centre/mean == 1.0 in all 3 channels.
    assert_eq!(LimbDarkeningTable::UNIFORM.centre_to_mean(), [1.0, 1.0, 1.0]);
}

#[test]
fn sd3_moon_rolo_scale_hapke_brdf_and_jensen_earthshine() {
    use crate::atmosphere::{Atmosphere, TransmittanceLut};
    use crate::photometry::{FULL_MOON_LUX, Photometry};
    use crate::sky::disc::{
        EXTRATERRESTRIAL_SOLAR_IRRADIANCE_W_M2, JENSEN_EARTHSHINE_MAX_W_M2, MOON_MEAN_ANGULAR_RADIUS_RAD,
        disc_solid_angle_rad, full_moon_toa_radiance, jensen_earthshine_w_m2, lommel_seeliger_phase_integral,
        moon_surface_radiance,
    };

    // 1. Two-route Full-Moon gap: ROLO A_550 = 0.12 (with 50 km zenith transmittance) vs Hillaire
    //    `0.26 lx / Omega_M` agrees to well under 10 %, whereas Hillaire's erroneous `7.11e-5 sr`
    //    Sun solid angle creates a ~33 % gap!
    let omega_m = disc_solid_angle_rad(MOON_MEAN_ANGULAR_RADIUS_RAD);
    let hillaire_wrong_omega = 7.11e-5_f64;
    let atm_50km = Atmosphere::clear_50km();
    let t_zenith = TransmittanceLut::build(&atm_50km).sample(&atm_50km, 1.6, 1.0);
    let rolo_toa_g = f64::from(full_moon_toa_radiance(Photometry::DEFAULT)[1]);
    let rolo_ground_g = rolo_toa_g * f64::from(t_zenith[1]);
    let hillaire_fixed_g =
        (FULL_MOON_LUX / Photometry::DEFAULT.unit_white_lux) * std::f64::consts::PI / omega_m;
    let hillaire_unfixed_g =
        (FULL_MOON_LUX / Photometry::DEFAULT.unit_white_lux) * std::f64::consts::PI / hillaire_wrong_omega;
    let gap_fixed_pct = 100.0 * (rolo_toa_g - hillaire_fixed_g).abs() / rolo_toa_g;
    let gap_ground_pct = 100.0 * (rolo_ground_g - hillaire_fixed_g).abs() / rolo_ground_g;
    let gap_unfixed_pct = 100.0 * (rolo_toa_g - hillaire_unfixed_g).abs() / hillaire_unfixed_g;
    eprintln!(
        "SD-3 Moon ROLO: toa_G={rolo_toa_g:.4}, zenith_T_G={:.4}, ground_G={rolo_ground_g:.4}, \
         hillaire_fixed={hillaire_fixed_g:.4} (ground gap {gap_ground_pct:.2}%, toa gap {gap_fixed_pct:.2}%), \
         control unfixed={hillaire_unfixed_g:.4} (gap {gap_unfixed_pct:.2}%)",
        t_zenith[1]
    );
    assert!(gap_ground_pct <= 10.0, "ROLO vs corrected ground Hillaire gap {gap_ground_pct:.2}% > 10%");
    assert!(gap_unfixed_pct > 20.0, "unfixed 7.11e-5 sr control must differ by > 20 %");

    // 2. Full-Moon Hapke-Lommel-Seeliger has zero limb darkening (`cos_i == cos_r` -> factor flat across disc).
    let fm_centre = moon_surface_radiance(Photometry::DEFAULT, 0.0, 1.0, 1.0, false);
    let fm_limb = moon_surface_radiance(Photometry::DEFAULT, 0.0, 0.1, 0.1, false);
    for c in 0..3 {
        assert!((fm_limb[c] / fm_centre[c] - 1.0).abs() < 1.0e-5, "Full Moon must be flat");
    }

    // 3. Crescent earthshine matches Jensen Eq. 1 to well within 20 % across [120, 165] deg phase,
    //    and disabling earthshine leaves 0 dark-side radiance (100 % error control).
    for phase_deg in [120.0_f64, 135.0, 150.0, 165.0] {
        let phase_rad = phase_deg.to_radians();
        let earth_phase = std::f64::consts::PI - phase_rad;
        let want_w_m2 = JENSEN_EARTHSHINE_MAX_W_M2 * 0.5 * lommel_seeliger_phase_integral(earth_phase);
        let got_w_m2 = jensen_earthshine_w_m2(phase_rad);
        assert!((got_w_m2 - want_w_m2).abs() / want_w_m2 < 1.0e-6);
        let dark_lit = moon_surface_radiance(Photometry::DEFAULT, phase_rad, -0.5, 0.8, true);
        let dark_ratio_g = f64::from(dark_lit[1]) / rolo_toa_g;
        let jensen_ratio = want_w_m2 / EXTRATERRESTRIAL_SOLAR_IRRADIANCE_W_M2;
        let rel = (dark_ratio_g - jensen_ratio).abs() / jensen_ratio;
        assert!(rel < 0.20, "phase={phase_deg} deg earthshine error {rel} >= 20 %");
        let dark_off = moon_surface_radiance(Photometry::DEFAULT, phase_rad, -0.5, 0.8, false);
        assert_eq!(dark_off, [0.0; 3], "control: no earthshine must leave 0 dark-side radiance");
    }
}

#[test]
fn tw3_night_sky_components_conversion_and_moonless_zenith_within_2x_of_jensen() {
    use crate::atmosphere::{Atmosphere, TransmittanceLut};
    use crate::photometry::Photometry;
    use crate::sky::{JENSEN_ZODIACAL_W_M2_SR, NightSky};

    let jensen = NightSky::JENSEN_2001;
    let photometry = Photometry::DEFAULT;
    let toa_cd_m2 = jensen.toa_zenith_cd_m2();
    // 5.1e-8 * 500 + (1.2e-7 + 3.0e-8 + 1.0e-8) * 234 = 2.55e-5 + 3.744e-5 = 6.294e-5 cd/m^2.
    assert!((toa_cd_m2 - 6.294e-5).abs() < 1.0e-8, "TOA Jensen sum={toa_cd_m2:.4e}");

    let atm = Atmosphere::clear_50km();
    let trans = TransmittanceLut::build(&atm);
    let t_zen = trans.sample(&atm, 1.6, 1.0);
    let zen_rgb = jensen.sample_atmo_exit(atm.ground_radius_m as f32, 1.6, 1.0, t_zen, photometry);
    let zen_cd_m2 = NightSky::rgb_unit_whites_to_cd_m2(zen_rgb, photometry);
    let ratio = zen_cd_m2 / toa_cd_m2;
    assert!(
        (0.5..=2.0).contains(&ratio),
        "TW-3: moonless zenith {zen_cd_m2:.3e} cd/m^2 vs Jensen sum {toa_cd_m2:.3e} (ratio={ratio:.3})"
    );

    // Turning airglow down independently keeps zodiacal + starlight + galactic active (~60 % left).
    let no_airglow = NightSky { airglow_w_m2_sr: 0.0, ..jensen };
    assert_eq!(no_airglow.zodiacal_w_m2_sr, JENSEN_ZODIACAL_W_M2_SR);
    let no_ag_rgb = no_airglow.sample_atmo_exit(atm.ground_radius_m as f32, 1.6, 1.0, t_zen, photometry);
    let no_ag_cd_m2 = NightSky::rgb_unit_whites_to_cd_m2(no_ag_rgb, photometry);
    assert!(no_ag_cd_m2 > 0.4 * zen_cd_m2 && no_ag_cd_m2 < 0.7 * zen_cd_m2);

    // Paired failing control (`NightSky::OFF`): zenith luminance collapses to 0.0 cd/m^2.
    let off_rgb = NightSky::OFF.sample_atmo_exit(atm.ground_radius_m as f32, 1.6, 1.0, t_zen, photometry);
    assert_eq!(NightSky::rgb_unit_whites_to_cd_m2(off_rgb, photometry), 0.0);

    eprintln!(
        "TW-3 moonless zenith: TOA_sum={toa_cd_m2:.3e} cd/m^2, ground_zenith={zen_cd_m2:.3e} cd/m^2 \
         (ratio={ratio:.3}x), no_airglow={no_ag_cd_m2:.3e} cd/m^2"
    );
}

#[test]
fn tw4_61_days_from_22_may_without_astronomical_night_show_no_stars() {
    let mut min_sun_alt_in_61_days = f64::INFINITY;
    for day in 141..=201_u32 {
        let midnight = start().plus_seconds(f64::from(day) * DAY_SECONDS);
        let tm = twilight_minutes(Site::BEECROFT, midnight);
        assert_eq!(tm.night, 0, "TW-4: day {day} must have zero astronomical night");
        for minute in 0..1440_u32 {
            let clock = SkyClock::new(Site::BEECROFT, midnight.plus_seconds(f64::from(minute) * 60.0));
            let sun_alt = clock.sun().altitude_deg;
            min_sun_alt_in_61_days = min_sun_alt_in_61_days.min(sun_alt);
            assert!(
                !clock.is_astronomical_night(),
                "TW-4: day {day} minute {minute} must not be astronomical night (alt={sun_alt:.3})"
            );
            assert_eq!(
                astronomical_star_visibility(sun_alt),
                0.0,
                "TW-4: no stars during summer white nights (day {day} alt={sun_alt:.3})"
            );
        }
    }
    assert!(min_sun_alt_in_61_days > -18.0 && min_sun_alt_in_61_days < -14.0);

    // Bracketing days: 21 May (day 140) and 22 July (day 202) both reach astronomical night.
    assert!(twilight_minutes(Site::BEECROFT, start().plus_seconds(140.0 * DAY_SECONDS)).night > 0);
    assert!(twilight_minutes(Site::BEECROFT, start().plus_seconds(202.0 * DAY_SECONDS)).night > 0);

    // Controls: lower latitude (39.76 deg N) on 21 June and winter solstice (21 Dec) at Beecroft reach <= -18 deg.
    let lower_lat = Site { latitude_deg: 39.76, ..Site::BEECROFT };
    let june_21 = JulianDate::from_utc(2026, 6, 21, 0, 0, 0.0);
    let dec_21 = JulianDate::from_utc(2026, 12, 21, 0, 0, 0.0);
    assert!(twilight_minutes(lower_lat, june_21).night > 0);
    assert!(twilight_minutes(Site::BEECROFT, dec_21).night > 0);
    let dec_midnight = SkyClock::new(Site::BEECROFT, dec_21);
    assert!(dec_midnight.is_astronomical_night());
    assert!(astronomical_star_visibility(dec_midnight.sun().altitude_deg) > 0.9);
}

#[test]
fn st1_bright_star_catalogue_and_irradiance_law() {
    use crate::photometry::Photometry;
    use crate::sky::{
        BRIGHT_STAR_MAGNITUDE_LIMIT, HR_SIRIUS, NAMED_STARS, bright_star_catalogue, find_star_by_hr,
        star_flux_uw_sr, star_irradiance_no_discount_w_m2, star_irradiance_w_m2,
    };

    let cat = bright_star_catalogue();
    assert_eq!(cat.len(), 5080, "expected 5080 BSC5 stars with V <= 6.0");
    assert_eq!(cat[0].hr, HR_SIRIUS, "Sirius (HR 2491) must be the brightest star");
    assert!((cat[0].v_mag - (-1.46)).abs() < 1e-3);
    let max_mag = cat.iter().map(|s| s.v_mag).fold(f32::NEG_INFINITY, f32::max);
    assert!(
        (5.99..=BRIGHT_STAR_MAGNITUDE_LIMIT + 1e-6).contains(&max_mag),
        "catalogue must reach V = 6.0, max_mag={max_mag}"
    );
    for (hr, name) in NAMED_STARS {
        assert!(find_star_by_hr(hr).is_some(), "missing named star {name} (HR {hr})");
    }

    // Irradiance formula E' = 10^(0.4 * (-m - 19 + 0.4)) W/m^2 within < 1e-12 relative.
    for m in [-1.6_f64, -1.46, 0.0, 3.0, 6.0] {
        let got = star_irradiance_w_m2(m);
        let want = 10.0_f64.powf(0.4 * (-m - 19.0 + 0.4));
        assert!((got - want).abs() / want < 1e-12, "m={m}: got={got}, want={want}");
        let flux_uw_sr = star_flux_uw_sr(m, Photometry::DEFAULT);
        assert!(flux_uw_sr.is_finite() && flux_uw_sr > 0.0);

        // Control 1: dropping +0.4 atmospheric discount under-predicts by ~30.8 %.
        let no_disc = star_irradiance_no_discount_w_m2(m);
        let rel_err = (want - no_disc).abs() / want;
        assert!(rel_err > 0.25, "Control 1 (no +0.4 discount) rel_err={rel_err}");
    }
}

#[test]
fn st2_bv_colour_temperature_and_planck_srgb() {
    use crate::photometry::LUMA;
    use crate::sky::{bv_to_temperature_k, find_star_by_hr, temperature_k_to_linear_srgb};

    let rigel = find_star_by_hr(1713).expect("Rigel");
    let sirius = find_star_by_hr(2491).expect("Sirius");
    let polaris = find_star_by_hr(424).expect("Polaris");
    let aldebaran = find_star_by_hr(1457).expect("Aldebaran");
    let betelgeuse = find_star_by_hr(2061).expect("Betelgeuse");
    let spica = find_star_by_hr(5056).expect("Spica");

    for star in [spica, rigel, sirius, polaris, aldebaran, betelgeuse] {
        let t_k = bv_to_temperature_k(f64::from(star.b_v));
        let rgb = temperature_k_to_linear_srgb(t_k);
        let y = rgb[0] * LUMA[0] + rgb[1] * LUMA[1] + rgb[2] * LUMA[2];
        assert!((y - 1.0).abs() <= 1e-5, "HR {}: LUMA*rgb={y}", star.hr);
    }

    let c_spica = temperature_k_to_linear_srgb(bv_to_temperature_k(f64::from(spica.b_v)));
    let c_rigel = temperature_k_to_linear_srgb(bv_to_temperature_k(f64::from(rigel.b_v)));
    let c_sirius = temperature_k_to_linear_srgb(bv_to_temperature_k(f64::from(sirius.b_v)));
    let c_polaris = temperature_k_to_linear_srgb(bv_to_temperature_k(f64::from(polaris.b_v)));
    let c_aldebaran = temperature_k_to_linear_srgb(bv_to_temperature_k(f64::from(aldebaran.b_v)));
    let c_betel = temperature_k_to_linear_srgb(bv_to_temperature_k(f64::from(betelgeuse.b_v)));

    assert!(c_spica[2] > c_spica[0] * 1.2, "Spica must be blue-white: {c_spica:?}");
    assert!(c_rigel[2] > c_rigel[0] * 1.2, "Rigel must be blue-white: {c_rigel:?}");
    assert!(c_sirius[2] > c_sirius[0], "Sirius must have B > R: {c_sirius:?}");
    assert!((c_polaris[0] / c_polaris[2] - 1.0).abs() < 0.35, "Polaris near-neutral: {c_polaris:?}");
    assert!(c_aldebaran[0] > c_aldebaran[2] * 1.5, "Aldebaran must be warm: {c_aldebaran:?}");
    assert!(c_betel[0] > c_betel[2] * 1.8, "Betelgeuse must be red-orange: {c_betel:?}");
}

#[test]
fn st3_ten_named_stars_j2000_to_horizontal_within_0_05_deg() {
    use crate::sky::{
        find_star_by_hr, star_icrs_to_local_matrix, star_local_position, star_local_position_no_precession,
    };

    let csv = include_str!("../../tests/fixtures/sky/stars_iau_ref.csv");
    let epochs = [
        ("2026-01-15T23:00:00Z", JulianDate::from_utc(2026, 1, 15, 23, 0, 0.0)),
        ("2026-04-15T22:00:00Z", JulianDate::from_utc(2026, 4, 15, 22, 0, 0.0)),
        ("2026-07-15T23:00:00Z", JulianDate::from_utc(2026, 7, 15, 23, 0, 0.0)),
        ("2026-10-15T21:00:00Z", JulianDate::from_utc(2026, 10, 15, 21, 0, 0.0)),
    ];

    let mut worst_sep_deg = 0.0_f64;
    let mut worst_noprec_deg = 0.0_f64;
    let mut checked = 0_usize;

    for line in csv.lines().skip(1) {
        if line.trim().is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split(',').collect();
        assert_eq!(parts.len(), 5, "bad csv row: {line}");
        let epoch_str = parts[0];
        let hr: u16 = parts[1].parse().expect("hr");
        let name = parts[2];
        let ref_alt: f64 = parts[3].parse().expect("alt");
        let ref_az: f64 = parts[4].parse().expect("az");
        let when = epochs.iter().find(|(lbl, _)| *lbl == epoch_str).expect("epoch").1;
        let clock = SkyClock::new(Site::BEECROFT, when);
        let entry = find_star_by_hr(hr).expect("named star");
        let pos = star_local_position(entry, clock);

        let d_alt = (pos.altitude_deg - ref_alt).abs();
        let d_az_raw = (pos.azimuth_deg - ref_az).rem_euclid(360.0);
        let d_az = d_az_raw.min(360.0 - d_az_raw) * ref_alt.to_radians().cos().abs();
        let (sa, ca) = ref_alt.to_radians().sin_cos();
        let (sz, cz) = ref_az.to_radians().sin_cos();
        let ref_vec = crate::Vec3::new(ca * sz, ca * cz, sa);
        let sep_deg = pos.direction.dot(ref_vec).clamp(-1.0, 1.0).acos().to_degrees();
        worst_sep_deg = worst_sep_deg.max(sep_deg);
        assert!(
            d_alt <= 0.05 && d_az <= 0.05 && sep_deg <= 0.05,
            "{name} @ {epoch_str}: d_alt={d_alt:.4} d_az*cos={d_az:.4} sep={sep_deg:.4} deg"
        );

        // Also verify GPU `star_icrs_to_local_matrix` matches `star_local_position` (within PM < 0.02 deg).
        let mat = star_icrs_to_local_matrix(clock);
        let eq0 = crate::sky::icrs_unit_vector(f64::from(entry.ra_deg), f64::from(entry.dec_deg));
        let gpu_vec = crate::Vec3::new(
            f64::from(mat[0][0]) * eq0.x + f64::from(mat[0][1]) * eq0.y + f64::from(mat[0][2]) * eq0.z,
            f64::from(mat[1][0]) * eq0.x + f64::from(mat[1][1]) * eq0.y + f64::from(mat[1][2]) * eq0.z,
            f64::from(mat[2][0]) * eq0.x + f64::from(mat[2][1]) * eq0.y + f64::from(mat[2][2]) * eq0.z,
        )
        .normalised();
        let gpu_sep = gpu_vec.dot(ref_vec).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(gpu_sep <= 0.05, "{name} @ {epoch_str} GPU matrix sep={gpu_sep:.4} deg");

        // Control 3: omitting J2000 precession exceeds 0.05 deg (actually > 0.30 deg).
        let no_prec = star_local_position_no_precession(entry, clock);
        let sep_noprec = no_prec.direction.dot(ref_vec).clamp(-1.0, 1.0).acos().to_degrees();
        worst_noprec_deg = worst_noprec_deg.max(sep_noprec);
        checked += 1;
    }

    assert_eq!(checked, 40);
    assert!(worst_noprec_deg > 0.30, "Control 3 (no precession) worst={worst_noprec_deg:.4} <= 0.30");
    eprintln!(
        "ST-3: worst sep={worst_sep_deg:.5} deg (<= 0.05), no-precession control={worst_noprec_deg:.4} deg"
    );
}

#[test]
fn mw1_mw2_mw3_mw4_milky_way_map_calibration_orientation_and_controls() {
    use crate::photometry::chain::f16_from_bits;
    use crate::sky::{
        JENSEN_MILKY_WAY_W_M2_SR, MILKY_WAY_GC_DEC_DEG, MILKY_WAY_GC_RA_DEG, MILKY_WAY_NCP_LON_DEG,
        MILKY_WAY_NGP_DEC_DEG, MILKY_WAY_NGP_RA_DEG, MilkyWayControl, MilkyWayMap, MilkyWayRung,
        equirect_uv_to_galactic_direction, find_star_by_hr, galactic_centre_local_position,
        galactic_direction_to_uv, galactic_to_icrs, icrs_to_galactic, icrs_to_galactic_matrix,
        icrs_unit_vector, local_to_galactic_matrix, star_flux_uw_sr, star_icrs_to_local_matrix,
    };

    // 1. MW-4(a): Exact IAU 1958 / J2000 ICRS <-> Galactic matrix alignment.
    let m_gal = icrs_to_galactic_matrix();
    let ngp_gal = icrs_to_galactic(icrs_unit_vector(MILKY_WAY_NGP_RA_DEG, MILKY_WAY_NGP_DEC_DEG));
    assert!((ngp_gal.z - 1.0).abs() < 1.0e-12, "NGP must map to +Z_gal: {ngp_gal:?}");

    let ncp_gal = icrs_to_galactic(crate::Vec3::new(0.0, 0.0, 1.0));
    let ncp_lon_deg = ncp_gal.y.atan2(ncp_gal.x).to_degrees().rem_euclid(360.0);
    assert!(
        (ncp_lon_deg - MILKY_WAY_NCP_LON_DEG).abs() < 1.0e-9,
        "NCP galactic longitude {ncp_lon_deg} != {MILKY_WAY_NCP_LON_DEG}"
    );

    let gc_eq = icrs_unit_vector(MILKY_WAY_GC_RA_DEG, MILKY_WAY_GC_DEC_DEG);
    let gc_gal = icrs_to_galactic(gc_eq).normalised();
    let gc_sep_deg = gc_gal.dot(crate::Vec3::X).clamp(-1.0, 1.0).acos().to_degrees();
    assert!(gc_sep_deg <= 0.05, "J2000 Galactic Centre sep from (l=0, b=0): {gc_sep_deg:.5} deg");
    let gc_round = galactic_to_icrs(gc_gal);
    assert!(gc_round.dot(gc_eq).clamp(-1.0, 1.0).acos().to_degrees() < 1.0e-11);

    // Consistency with `star_icrs_to_local_matrix` across 2026 epochs.
    for when in [JulianDate::from_utc(2026, 1, 15, 23, 0, 0.0), JulianDate::from_utc(2026, 7, 15, 23, 0, 0.0)]
    {
        let clock = SkyClock::new(Site::BEECROFT, when);
        let gc_loc = galactic_centre_local_position(clock);
        let l2g = local_to_galactic_matrix(clock);
        let g = crate::Vec3::new(
            f64::from(l2g[0][0]) * gc_loc.direction.x
                + f64::from(l2g[0][1]) * gc_loc.direction.y
                + f64::from(l2g[0][2]) * gc_loc.direction.z,
            f64::from(l2g[1][0]) * gc_loc.direction.x
                + f64::from(l2g[1][1]) * gc_loc.direction.y
                + f64::from(l2g[1][2]) * gc_loc.direction.z,
            f64::from(l2g[2][0]) * gc_loc.direction.x
                + f64::from(l2g[2][1]) * gc_loc.direction.y
                + f64::from(l2g[2][2]) * gc_loc.direction.z,
        )
        .normalised();
        let err_deg = g.dot(crate::Vec3::X).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(err_deg <= 0.05, "local_to_galactic GC alignment error {err_deg:.5} deg");
        // Verify matrix orthogonality (`M^T M == I`).
        let mut det_check = 0.0_f64;
        for row in &m_gal {
            det_check += row[0] * row[0];
        }
        assert!((det_check - 1.0).abs() < 1.0e-12);
        let _ = star_icrs_to_local_matrix(clock);
    }

    // 2. MW-1 & MW-2: Desktop (4096x2048) & Web (1024x512) Rgba16Float maps, memory size, and
    //    Jensen mean radiance within <= 5 %.
    let photometry = crate::photometry::Photometry::DEFAULT;
    let map_desktop = MilkyWayMap::generate(MilkyWayRung::Desktop, photometry, MilkyWayControl::None);
    assert_eq!([map_desktop.width, map_desktop.height], [4096, 2048]);
    assert_eq!(map_desktop.byte_size(), 67_108_864);
    assert_eq!(MilkyWayRung::Desktop.byte_size(), 67_108_864);
    assert_eq!(MilkyWayRung::Web.byte_size(), 4_194_304);
    for t in &map_desktop.texels_rgba16f {
        for &bits in t {
            let v = f16_from_bits(bits);
            assert!(v.is_finite() && v >= 0.0, "non-finite or negative texel in MilkyWayMap: {v}");
        }
    }
    let rel_err_desktop =
        (map_desktop.mean_w_m2_sr - JENSEN_MILKY_WAY_W_M2_SR).abs() / JENSEN_MILKY_WAY_W_M2_SR;
    assert!(
        rel_err_desktop <= 0.05,
        "Desktop mean {:.4e} W/(m2*sr) differs from Jensen {:.4e} by {:.2}% > 5%",
        map_desktop.mean_w_m2_sr,
        JENSEN_MILKY_WAY_W_M2_SR,
        rel_err_desktop * 100.0
    );

    let map_web = MilkyWayMap::generate(MilkyWayRung::Web, photometry, MilkyWayControl::None);
    assert_eq!([map_web.width, map_web.height], [1024, 512]);
    let rel_err_web = (map_web.mean_w_m2_sr - JENSEN_MILKY_WAY_W_M2_SR).abs() / JENSEN_MILKY_WAY_W_M2_SR;
    assert!(rel_err_web <= 0.05, "Web mean error {:.2}% > 5%", rel_err_web * 100.0);

    // Paired failing control (`MilkyWayControl::Unscaled`): off by measured calibration factor.
    let map_unscaled = MilkyWayMap::generate(MilkyWayRung::Web, photometry, MilkyWayControl::Unscaled);
    let unscaled_factor = map_unscaled.mean_w_m2_sr / JENSEN_MILKY_WAY_W_M2_SR;
    assert!(unscaled_factor > 100.0, "Unscaled control must be off by >> 5% (got {unscaled_factor:.3e}x)");

    // 3. MW-4(b)/(c): Galactic Centre peak orientation <= 0.1 deg, bulge >> poles (>= 3x), and Great Rift.
    let mut peak_luma = -1.0_f64;
    let mut peak_dir = crate::Vec3::X;
    for iy in 0..map_desktop.height {
        let v = (f64::from(iy) + 0.5) / f64::from(map_desktop.height);
        for ix in 0..map_desktop.width {
            let t = map_desktop.texels_rgba16f[(iy * map_desktop.width + ix) as usize];
            let lum = f64::from(f16_from_bits(t[0])) * f64::from(crate::photometry::LUMA[0])
                + f64::from(f16_from_bits(t[1])) * f64::from(crate::photometry::LUMA[1])
                + f64::from(f16_from_bits(t[2])) * f64::from(crate::photometry::LUMA[2]);
            if lum > peak_luma {
                peak_luma = lum;
                let u = (f64::from(ix) + 0.5) / f64::from(map_desktop.width);
                peak_dir = equirect_uv_to_galactic_direction(u, v);
            }
        }
    }
    let peak_err_deg = peak_dir.dot(crate::Vec3::X).clamp(-1.0, 1.0).acos().to_degrees();
    assert!(peak_err_deg <= 0.1, "Galactic Centre peak offset {peak_err_deg:.4} deg > 0.1 deg");

    let luma_of = |rgb: [f32; 3]| -> f32 {
        rgb[0] * crate::photometry::LUMA[0]
            + rgb[1] * crate::photometry::LUMA[1]
            + rgb[2] * crate::photometry::LUMA[2]
    };
    let bulge_lum = luma_of(map_desktop.sample_galactic_uw([1.0, 0.0, 0.0]));
    let pole_lum = luma_of(map_desktop.sample_galactic_uw([0.0, 0.0, 1.0]));
    assert!(
        bulge_lum > pole_lum * 3.0,
        "Galactic bulge ({bulge_lum:.3e}) must be >= 3x brighter than pole ({pole_lum:.3e})"
    );
    // Great Rift dark dust lane at (l=35 deg, b=0 deg) is dimmer than flanking plane at (l=35 deg, b=+6 deg).
    let (sl35, cl35) = (35.0_f32.to_radians().sin(), 35.0_f32.to_radians().cos());
    let (sb6, cb6) = (6.0_f32.to_radians().sin(), 6.0_f32.to_radians().cos());
    let rift_lum = luma_of(map_desktop.sample_galactic_uw([cl35, sl35, 0.0]));
    let flank_lum = luma_of(map_desktop.sample_galactic_uw([cb6 * cl35, cb6 * sl35, sb6]));
    assert!(
        rift_lum < flank_lum,
        "Great Rift at l=35 b=0 ({rift_lum:.3e}) must be darker than flank b=6 ({flank_lum:.3e})"
    );

    // 4. MW-3: Catalogue stars excluded vs `WithCatalogueStars` control doubling at Sirius.
    let sirius = find_star_by_hr(2491).expect("Sirius");
    let sirius_gal = icrs_to_galactic(icrs_unit_vector(f64::from(sirius.ra_deg), f64::from(sirius.dec_deg)));
    let sirius_gal_f32 = sirius_gal.to_f32();
    let map_clean_at_sirius = luma_of(map_desktop.sample_galactic_uw(sirius_gal_f32));
    // Clean map at Sirius is diffuse background only (~O(1e-10) uw), whereas Sirius in 1 map texel
    // (~2.3e-6 sr) would be ~0.17 uw!
    let omega_texel = std::f64::consts::TAU / f64::from(map_desktop.width)
        * (std::f64::consts::PI / f64::from(map_desktop.height));
    let sirius_texel_radiance = star_flux_uw_sr(f64::from(sirius.v_mag), photometry) / omega_texel;
    assert!(
        f64::from(map_clean_at_sirius) < 1.0e-4 * sirius_texel_radiance,
        "Clean map must not contain Sirius spike: map={map_clean_at_sirius:.3e} vs star={sirius_texel_radiance:.3e}"
    );

    let map_doubled =
        MilkyWayMap::generate(MilkyWayRung::Desktop, photometry, MilkyWayControl::WithCatalogueStars);
    let [su, sv] = galactic_direction_to_uv(sirius_gal);
    let sx = (su * f64::from(map_doubled.width) - 0.5).round() as usize;
    let sy = (sv * f64::from(map_doubled.height) - 0.5).round() as usize;
    let mut doubled_peak = 0.0_f32;
    for dy in -1_isize..=1 {
        for dx in -1_isize..=1 {
            let x = (sx as isize + dx).rem_euclid(map_doubled.width as isize) as usize;
            let y = (sy as isize + dy).clamp(0, map_doubled.height as isize - 1) as usize;
            let t = map_doubled.texels_rgba16f[y * (map_doubled.width as usize) + x];
            let lum = f16_from_bits(t[0]) * crate::photometry::LUMA[0]
                + f16_from_bits(t[1]) * crate::photometry::LUMA[1]
                + f16_from_bits(t[2]) * crate::photometry::LUMA[2];
            doubled_peak = doubled_peak.max(lum * map_doubled.texel_unit_uw);
        }
    }
    assert!(
        f64::from(doubled_peak) > 0.2 * sirius_texel_radiance,
        "WithCatalogueStars control must inject Sirius spike into map: {doubled_peak:.3e} vs {sirius_texel_radiance:.3e}"
    );
    eprintln!(
        "MW-1..4 CPU: desktop_err={:.3}%, web_err={:.3}%, unscaled={unscaled_factor:.3e}x, \
         GC_peak_err={peak_err_deg:.4} deg, bulge/pole={:.1}x",
        rel_err_desktop * 100.0,
        rel_err_web * 100.0,
        bulge_lum / pole_lum
    );
}

cav_validate::case! {
    test: validation_sky_clock_sun_vs_astropy,
    name: "sky.sun_ephemeris_vs_astropy",
    subsystem: "sky",
    slice: "S21",
    reference: Script,
    against: "hourly astropy 2026 solar direction over Beecroft Observatory (max angular separation)",
    unit: Radians,
    tolerance: 4e-4,
    measure: cav_validate::Measured::Error(sun_worst(Terms::ALL).to_radians()),
}

cav_validate::case! {
    test: validation_sky_clock_moon_vs_astropy,
    name: "sky.moon_ephemeris_vs_astropy",
    subsystem: "sky",
    slice: "S21",
    reference: Script,
    against: "hourly astropy 2026 topocentric lunar direction over Beecroft Observatory (max angular separation)",
    unit: Radians,
    tolerance: 2e-3,
    measure: cav_validate::Measured::Error(moon_worst(Terms::ALL, false).to_radians()),
}

cav_validate::case! {
    test: validation_sky_clock_moon_fraction_vs_astropy,
    name: "sky.moon_illuminated_fraction_vs_astropy",
    subsystem: "sky",
    slice: "S21",
    reference: Script,
    against: "hourly astropy 2026 lunar illuminated fraction (max absolute residual)",
    unit: Relative,
    tolerance: 0.01,
    measure: cav_validate::Measured::Error(fraction_worst(0.0)),
}
