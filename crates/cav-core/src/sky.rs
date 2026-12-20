//! Where the Sun and the Moon are: a UTC instant and a site in, two directions and a phase out
//! (TASK-S21-26, `docs/research/atmosphere.md` §3 and §5.2).
//!
//! **One module for the sky, the tide and the shadow-casting sun.** The renderer's sky (the Sun's
//! disc and light, the Moon's disc and phase, twilight, the stars' sidereal turn) and the tide and
//! frame tasks (S14) all call [`SkyClock`], so they cannot disagree about the time. The accuracy is
//! stated once, below, and a better ephemeris later replaces the series behind the same functions.
//!
//! **Rendering grade.** Measured against astropy's apparent position (refraction off) at the
//! default site, hourly over 2026 (`tests.rs`, `docs/slices/S21/TASK-S21-26-report.md`): the Sun
//! within **0.02°** (0.0098° measured), the Moon within **0.1°** (0.099° measured), the
//! Moon's illuminated fraction within **0.01** (0.0005). The Sun's disc is 0.53° across and the
//! Moon's 0.52°, so each is placed to a few per cent of its diameter. That is not tide grade
//! (arc-seconds) and not refraction: [`refraction_deg`] is separate and optional.
//!
//! **The series.**
//! - Sun: the US Naval Observatory's "Computing approximate solar coordinates" (mean longitude and
//!   anomaly, the equation of centre `1.915 sin g + 0.020 sin 2g`, the obliquity), claimed 1′
//!   within two centuries of 2000.
//! - Moon: Jensen's appendix (*Realistic modelling of the night sky*, 2001): ecliptic longitude
//!   (13 terms), latitude (7) and parallax (7), claimed 8′; the Moon's distance is the parallax's
//!   inverse. The parallax is applied to the observer on a spheroid (the geocentric radius and
//!   the geodetic tilt of the vertical), so the topocentric Moon is not a spherical-Earth
//!   approximation.
//! - Time: Greenwich mean sidereal time `280.46061837° + 360.98564736629° · D` (`D` days from
//!   J2000.0, UTC taken as UT1: the difference of under 0.9 s is 0.004° of rotation, inside the
//!   series).
//!
//! **Frames and units.** Directions are unit vectors in the world's frame: x east, y north, z up
//! (`docs/ARCHITECTURE.md`); azimuth is clockwise from north, `atan2(east, north)`, in degrees in
//! `[0, 360)`; altitude is in degrees above the geometric horizon. The site's longitude is east
//! positive, its height is metres above the ellipsoid, and a time is UTC.
//!
//! **Time is two parts.** [`JulianDate`] keeps the whole day and the fraction of the day apart, so a
//! Julian date near 2.46×10⁶ days (whose one-`f64` spacing is 40 µs, 1.7×10⁻⁷° of the Earth's
//! turn) keeps the second the caller gave it. Two splits of one instant normalise to the same
//! bits.
//!
//! **Same bytes.** The sines and cosines are [`crate::trig`], the same bits on every platform;
//! the rest is `+ − × ÷ √`. The inverse functions that turn a vector into altitude and azimuth
//! (`atan2`, `asin`) are the platform's and may differ in the last bit between platforms, so the
//! unit vectors are the contract and the angles are for display and for tests.
//!
//! **What it is not.** Not an almanac: no planets, no nutation, no light-time, no libration, no
//! eclipses (the Sun and Moon never cover each other here), and the Sun's distance is its mean.

use crate::maths::Vec3;
use crate::time::{self, Time};
use crate::trig::{cos_turns, sin_cos_turns, sin_turns};

/// The J2000.0 epoch, `JD 2451545.0` (2000-01-01 12:00 TT), as a Julian day number.
const J2000_DAY_NUMBER: i64 = 2_451_545;
/// Seconds in a day.
const DAY_SECONDS: f64 = 86_400.0;
/// The Earth's equatorial radius, WGS-84, in metres.
pub const EARTH_RADIUS_M: f64 = 6_378_137.0;
/// The Moon's mean radius, IAU, in metres.
pub const MOON_RADIUS_M: f64 = 1_737_400.0;
/// The Sun's angular radius at one astronomical unit, in radians: the IAU nominal radius
/// 695 700 km over 149 597 870.7 km. The distance varies by ±1.7 % in the year; the mean is used.
pub const SUN_ANGULAR_RADIUS_RAD: f64 = 695_700.0 / 149_597_870.7;
/// One radian in turns.
const TURNS_PER_RAD: f64 = 1.0 / std::f64::consts::TAU;
/// One degree in turns.
const TURNS_PER_DEG: f64 = 1.0 / 360.0;

/// Where on the Earth the observer is: the sky is the one over this point.
///
/// Frame: the local one, x east, y north, z up. The default is the Beecroft Building, Oxford,
/// at **51.76° N, 1.26° W, 60 m** (`reference/milestones/M17-site-and-baseline.md` names the
/// building; the coordinates are the note's, from memory, pending George: `plan/PROGRESS.md`
/// "For George"). Its `Ω cos φ = 4.5×10⁻⁵ rad/s` gives 51.89°, 0.13° away.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Site {
    /// Geodetic latitude in degrees, north positive, in `[-90, 90]`.
    pub latitude_deg: f64,
    /// Longitude in degrees, **east** positive (Oxford is negative).
    pub longitude_deg: f64,
    /// Height above the ellipsoid in metres.
    pub height_m: f64,
}

impl Site {
    /// The default site, 51.76° N, 1.26° W, 60 m (pending George).
    pub const BEECROFT: Self = Self { latitude_deg: 51.76, longitude_deg: -1.26, height_m: 60.0 };
}

impl Default for Site {
    fn default() -> Self {
        Self::BEECROFT
    }
}

/// An instant in UTC as a Julian date in two parts: a whole Julian day number and the fraction
/// of the day since the midnight that starts it.
///
/// `day_number` is the Julian day number of the *noon* of the calendar date (2000-01-01 is
/// 2451545), so the date's midnight is JD `day_number − 0.5`. The fraction is in `[0, 1)` after
/// construction: every constructor normalises, so one instant given as `(2461041, 1.25)` or
/// `(2461042, 0.25)` or `JD 2461041.75 + 0.5` is the same bits. UTC is used as UT1 and the
/// leap seconds are not tracked (the series is good to minutes of arc; a second is 15″).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JulianDate {
    day_number: i64,
    fraction: f64,
}

impl JulianDate {
    /// The instant `whole + fraction` days of Julian date, `whole` any `f64` (a half-integer at a
    /// midnight, a day count at noon) and `fraction` days (any size or sign) to add: the two are
    /// summed so that the whole day is kept apart from the rest and the result is normalised.
    /// A non-finite input gives a NaN fraction. (J2000.0 is `from_utc(2000, 1, 1, 12, 0, 0.0)`.)
    #[must_use]
    pub fn from_parts(whole: f64, fraction: f64) -> Self {
        // `whole + 0.5` is exact for any |whole| < 2^51; its floor is the noon's number of the
        // calendar date the instant falls in, and the remainder (exact) is the day's fraction.
        let shifted = whole + 0.5;
        let floor = shifted.floor();
        let mut frac = fraction + (shifted - floor);
        let carry = frac.floor();
        frac -= carry;
        // `frac` is in [0, 1) except where rounding gave 1.0 exactly: fold that one in.
        let (carry, frac) = if frac >= 1.0 { (carry + 1.0, 0.0) } else { (carry, frac) };
        #[allow(clippy::cast_possible_truncation)]
        let day_number = (floor + carry) as i64;
        Self { day_number, fraction: frac }
    }

    /// The instant of a calendar date and time in UTC, proleptic Gregorian: year, month `1..=12`,
    /// day `1..=31`, hour, minute, second (fractions allowed). Integer arithmetic for the date
    /// (Fliegel and Van Flandern), so it is exact for any year.
    #[must_use]
    pub fn from_utc(year: i32, month: u32, day: u32, hour: u32, minute: u32, second: f64) -> Self {
        let a = (14 - i64::from(month)) / 12;
        let y = i64::from(year) + 4800 - a;
        let m = i64::from(month) + 12 * a - 3;
        let day_number = i64::from(day) + (153 * m + 2) / 5 + 365 * y + y / 4 - y / 100 + y / 400 - 32_045;
        #[allow(clippy::cast_precision_loss)]
        let whole = day_number as f64 - 0.5;
        let seconds = f64::from(hour) * 3600.0 + f64::from(minute) * 60.0 + second;
        Self::from_parts(whole, seconds / DAY_SECONDS)
    }

    /// The whole Julian day number of the noon of this instant's UTC calendar date.
    #[must_use]
    pub const fn day_number(self) -> i64 {
        self.day_number
    }

    /// The fraction of the UTC day since its midnight, in `[0, 1)`.
    #[must_use]
    pub const fn day_fraction(self) -> f64 {
        self.fraction
    }

    /// The Julian date as one `f64`, days. Its spacing is 40 µs at this epoch: for display, not
    /// for the series (which take the two parts through [`Self::days_since_j2000`]).
    #[must_use]
    pub fn jd(self) -> f64 {
        #[allow(clippy::cast_precision_loss)]
        let whole = self.day_number as f64;
        whole - 0.5 + self.fraction
    }

    /// Days since J2000.0 (JD 2451545.0), with the whole day taken off before the fraction is
    /// added, so the one rounding is at the size of `D` (about 10⁴ days, 1.8×10⁻¹² day).
    #[must_use]
    pub fn days_since_j2000(self) -> f64 {
        #[allow(clippy::cast_precision_loss)]
        let whole = (self.day_number - J2000_DAY_NUMBER) as f64;
        (whole - 0.5) + self.fraction
    }

    /// This instant `seconds` later (negative for earlier), re-normalised.
    #[must_use]
    pub fn plus_seconds(self, seconds: f64) -> Self {
        #[allow(clippy::cast_precision_loss)]
        let whole = self.day_number as f64 - 0.5;
        Self::from_parts(whole, self.fraction + seconds / DAY_SECONDS)
    }

    /// This instant plus a length on the scene's clock ([`Time`], seconds): a scene whose
    /// `t = 0` is `self` has this wall time at `t`. The span part is added as whole spans of
    /// 2²⁰ s, so a run of years keeps its second.
    #[must_use]
    pub fn plus_time(self, t: Time) -> Self {
        #[allow(clippy::cast_precision_loss)]
        let span_days = t.span() as f64 * (time::SPAN / DAY_SECONDS);
        let whole_days = span_days.floor();
        #[allow(clippy::cast_precision_loss)]
        let whole = self.day_number as f64 - 0.5 + whole_days;
        Self::from_parts(whole, self.fraction + (span_days - whole_days) + t.offset() / DAY_SECONDS)
    }
}

/// A direction in the sky from the site, with the angles it reads as.
///
/// Frame: `direction` is a unit vector (x east, y north, z up). The angles are derived from it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkyPosition {
    /// The unit vector towards the body in the local frame (east, north, up).
    pub direction: Vec3,
    /// Altitude above the geometric horizon, degrees, in `[-90, 90]`.
    pub altitude_deg: f64,
    /// Azimuth clockwise from north, degrees, in `[0, 360)`.
    pub azimuth_deg: f64,
}

impl SkyPosition {
    fn from_vector(v: Vec3) -> Self {
        let d = v.normalised();
        let altitude_deg = d.z.clamp(-1.0, 1.0).asin().to_degrees();
        let mut azimuth_deg = d.x.atan2(d.y).to_degrees();
        if azimuth_deg < 0.0 {
            azimuth_deg += 360.0;
        }
        if azimuth_deg >= 360.0 {
            azimuth_deg = 0.0;
        }
        Self { direction: d, altitude_deg, azimuth_deg }
    }
}

/// The Moon: where it is and how much of it is lit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoonState {
    /// Where the topocentric Moon is (parallax included).
    pub position: SkyPosition,
    /// The distance from the observer to the Moon, in Earth equatorial radii (about 56 to 64).
    pub distance_earth_radii: f64,
    /// The disc's angular radius in radians (about 4.5×10⁻³; the Sun's is 4.65×10⁻³).
    pub angular_radius_rad: f64,
    /// The geocentric elongation from the Sun in radians in `[0, π]`: 0 at new Moon, π at full.
    pub elongation_rad: f64,
    /// The fraction of the disc that is lit, `(1 − cos ψ) / 2` for the elongation `ψ`, in `[0, 1]`:
    /// 0 at new Moon, 1 at full. (The note's `m7_moon.py` computed `(1 + cos ψ) / 2`, the unlit
    /// fraction, in both the series and the oracle, so its error figure stands; see the report.)
    pub illuminated_fraction: f64,
    /// True while the Moon is east of the Sun on the ecliptic (the evening Moon, growing).
    pub waxing: bool,
}

/// Where the Sun and Moon are at one instant: what the sky and the tide read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkyState {
    /// The Sun's direction.
    pub sun: SkyPosition,
    /// The Moon's direction and phase.
    pub moon: MoonState,
}

/// Which terms of the series are used: the real series has all of them; each switch off is a
/// test's control (a property broken on purpose), not a mode of the module.
#[derive(Clone, Copy)]
struct Terms {
    /// The Sun's equation of centre, `1.915 sin g + 0.020 sin 2g`.
    centre: bool,
    /// The Moon's parallax (the observer is not at the Earth's centre).
    parallax: bool,
}

impl Terms {
    const ALL: Self = Self { centre: true, parallax: true };
}

/// The sky's clock: a site and an instant (UTC). Cheap to copy; all the answers are pure
/// functions of the two (no state, no time read from the machine).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkyClock {
    /// The observer.
    pub site: Site,
    /// The instant, UTC.
    pub when: JulianDate,
}

impl SkyClock {
    /// A clock at `site` showing `when`.
    #[must_use]
    pub const fn new(site: Site, when: JulianDate) -> Self {
        Self { site, when }
    }

    /// The same site, `seconds` later.
    #[must_use]
    pub fn advanced_seconds(self, seconds: f64) -> Self {
        Self { site: self.site, when: self.when.plus_seconds(seconds) }
    }

    /// The Sun's direction, altitude and azimuth.
    #[must_use]
    pub fn sun(self) -> SkyPosition {
        sun_with(self.site, self.when, Terms::ALL).0
    }

    /// The Moon's direction, distance, phase and whether it waxes.
    #[must_use]
    pub fn moon(self) -> MoonState {
        moon_with(self.site, self.when, Terms::ALL)
    }

    /// Both bodies at once.
    #[must_use]
    pub fn state(self) -> SkyState {
        SkyState { sun: self.sun(), moon: self.moon() }
    }

    /// True during astronomical night (`sun().altitude_deg <= ASTRONOMICAL_NIGHT_SUN_ALTITUDE_DEG`,
    /// `-18°`), when astronomical twilight has ended (`atmosphere.md` §3.3).
    #[must_use]
    pub fn is_astronomical_night(self) -> bool {
        self.sun().altitude_deg <= ASTRONOMICAL_NIGHT_SUN_ALTITUDE_DEG
    }
}

/// Greenwich mean sidereal time at `D` days from J2000.0, in turns in `[0, 1)`.
/// `280.46061837° + 360.98564736629° · D`, with the whole days' rotations dropped exactly: the
/// whole part of `D` contributes `D_whole × 0.98564736629°` (the excess of the sidereal over the
/// solar day) mod 360.
fn gmst_turns(d: f64) -> f64 {
    let whole = d.floor();
    let frac = d - whole;
    // 360.98564736629 = 360 + 0.98564736629: whole days add only the 0.98564…° (mod 1 turn).
    let turns = 280.460_618_37 * TURNS_PER_DEG
        + whole * (0.985_647_366_29 * TURNS_PER_DEG)
        + frac * (360.985_647_366_29 * TURNS_PER_DEG);
    turns - turns.floor()
}

/// The Sun's unit vector in the local frame (east, north, up) and its geocentric ecliptic
/// longitude in radians.
fn sun_with(site: Site, when: JulianDate, terms: Terms) -> (SkyPosition, f64) {
    let d = when.days_since_j2000();
    // USNO approximate solar coordinates. Angles in turns.
    let g = (357.529 + 0.985_600_28 * d) * TURNS_PER_DEG;
    let centre = if terms.centre { 1.915 * sin_turns(g) + 0.020 * sin_turns(2.0 * g) } else { 0.0 };
    let l = (280.459 + 0.985_647_36 * d + centre) * TURNS_PER_DEG;
    let e = (23.439 - 0.000_000_36 * d) * TURNS_PER_DEG;
    let (sl, cl) = sin_cos_turns(l);
    let (se, ce) = sin_cos_turns(e);
    // Ecliptic (cos L, sin L, 0) tilted by the obliquity about the x axis: equatorial.
    let eq = Vec3::new(cl, ce * sl, se * sl);
    let local = equatorial_to_local(eq, gmst_turns(d), site);
    let longitude = (l - l.floor()) * std::f64::consts::TAU;
    (SkyPosition::from_vector(local), longitude)
}

/// An equatorial vector (x to the vernal equinox, z to the pole) in the local frame (east,
/// north, up) at sidereal time `gmst` (turns) at the site.
fn equatorial_to_local(eq: Vec3, gmst: f64, site: Site) -> Vec3 {
    let lst = gmst + site.longitude_deg * TURNS_PER_DEG;
    let (s_t, c_t) = sin_cos_turns(lst);
    let (s_p, c_p) = sin_cos_turns(site.latitude_deg * TURNS_PER_DEG);
    // Rotate about the pole to the local meridian: x' toward the meridian, y' east.
    let xh = eq.x * c_t + eq.y * s_t;
    let yh = -eq.x * s_t + eq.y * c_t;
    let up = xh * c_p + eq.z * s_p;
    let north = -xh * s_p + eq.z * c_p;
    Vec3::new(yh, north, up)
}

/// The observer's position in the local frame, in Earth equatorial radii: from the Earth's
/// centre to the site along the geocentric radius, which leans from the geodetic vertical
/// towards the equator by `φ − φ'` (the geodetic minus the geocentric latitude).
fn observer_in_local(site: Site) -> Vec3 {
    let phi = site.latitude_deg * TURNS_PER_DEG;
    // The spheroid: geocentric radius `ρ ≈ 0.998327 + 0.001676 cos 2φ` and the tilt
    // `φ − φ' ≈ 692.73″ sin 2φ − 1.16″ sin 4φ` (Meeus, Astronomical Algorithms, ch. 11).
    let rho = 0.998_327_1 + 0.001_676_4 * cos_turns(2.0 * phi) + site.height_m / EARTH_RADIUS_M;
    let tilt_rad = (692.73 * sin_turns(2.0 * phi) - 1.16 * sin_turns(4.0 * phi)) / 206_264.806_247;
    let (s, c) = sin_cos_turns(tilt_rad * TURNS_PER_RAD);
    Vec3::new(0.0, -rho * s, rho * c)
}

/// The Moon by Jensen's series, and its phase from the Sun's longitude.
fn moon_with(site: Site, when: JulianDate, terms: Terms) -> MoonState {
    let d = when.days_since_j2000();
    let t = d / 36_525.0;
    let tr = TURNS_PER_RAD;
    // Jensen (2001) appendix: mean longitude, anomalies and elongation, radians.
    let l0 = 3.8104 + 8399.7091 * t;
    let m0 = 2.3554 + 8328.6911 * t;
    let m = 6.2300 + 628.3019 * t;
    let f = 1.6280 + 8433.4663 * t;
    let dd = 5.1985 + 7771.3772 * t;
    let s = |a: f64| sin_turns(a * tr);
    let c = |a: f64| cos_turns(a * tr);
    let lambda =
        l0 + 0.1098 * s(m0) + 0.0222 * s(2.0 * dd - m0) + 0.0115 * s(2.0 * dd) + 0.0037 * s(2.0 * m0)
            - 0.0032 * s(m)
            - 0.0020 * s(2.0 * f)
            + 0.0010 * s(2.0 * dd - 2.0 * m0)
            + 0.0010 * s(2.0 * dd - m - m0)
            + 0.0009 * s(2.0 * dd + m0)
            + 0.0008 * s(2.0 * dd - m)
            + 0.0007 * s(m0 - m)
            - 0.0006 * s(dd)
            - 0.0005 * s(m + m0);
    let beta = 0.0895 * s(f)
        + 0.0049 * s(m0 + f)
        + 0.0048 * s(m0 - f)
        + 0.0030 * s(2.0 * dd - f)
        + 0.0010 * s(2.0 * dd + f - m0)
        + 0.0008 * s(2.0 * dd - f - m0)
        + 0.0006 * s(2.0 * dd + f);
    let parallax = 0.016_593
        + 0.000_904 * c(m0)
        + 0.000_166 * c(2.0 * dd - m0)
        + 0.000_137 * c(2.0 * dd)
        + 0.000_049 * c(2.0 * m0)
        + 0.000_015 * c(2.0 * dd + m0)
        + 0.000_009 * c(2.0 * dd - m);
    let distance = 1.0 / parallax; // geocentric, Earth radii
    let (sl, cl) = sin_cos_turns(lambda * tr);
    let (sb, cb) = sin_cos_turns(beta * tr);
    // The unit vector in ecliptic coordinates, then equatorial by the obliquity of Jensen.
    let ecl = Vec3::new(cl * cb, sl * cb, sb);
    let (se, ce) = sin_cos_turns((0.409_093 - 0.000_227 * t) * tr);
    let eq_unit = Vec3::new(ecl.x, ecl.y * ce - ecl.z * se, ecl.y * se + ecl.z * ce);
    let geocentric = equatorial_to_local(eq_unit, gmst_turns(d), site);
    let mut topo = Vec3::new(geocentric.x * distance, geocentric.y * distance, geocentric.z * distance);
    if terms.parallax {
        let o = observer_in_local(site);
        topo = Vec3::new(topo.x - o.x, topo.y - o.y, topo.z - o.z);
    }
    let topo_distance = (topo.x * topo.x + topo.y * topo.y + topo.z * topo.z).sqrt();
    // Phase: the geocentric elongation from the Sun's ecliptic longitude.
    let (_, sun_longitude) = sun_with(site, when, Terms::ALL);
    let (ss, cs) = sin_cos_turns(sun_longitude * tr);
    let cos_psi = (ecl.x * cs + ecl.y * ss).clamp(-1.0, 1.0);
    // sin(λ_moon − λ_sun) > 0: the Moon is east of the Sun, so it is growing.
    let east_of_sun = cs * ecl.y - ss * ecl.x > 0.0;
    MoonState {
        position: SkyPosition::from_vector(topo),
        distance_earth_radii: topo_distance,
        angular_radius_rad: (MOON_RADIUS_M / (topo_distance * EARTH_RADIUS_M)).asin(),
        elongation_rad: cos_psi.acos(),
        illuminated_fraction: 0.5 * (1.0 - cos_psi),
        waxing: east_of_sun,
    }
}

/// Atmospheric refraction to add to a geometric altitude, in degrees: Bennett's formula
/// (Meeus, *Astronomical Algorithms*, 16.4) for 1010 hPa and 10 °C, `R = 1/tan(h + 7.31/(h + 4.4))`
/// arcminutes with `h` in degrees. 0.57° at the horizon, 0.016° at 45°; it is not applied by the
/// module's other functions. Below −1° it is zero (the formula is not valid there).
#[must_use]
pub fn refraction_deg(altitude_deg: f64) -> f64 {
    if altitude_deg < -1.0 {
        return 0.0;
    }
    let arg = (altitude_deg + 7.31 / (altitude_deg + 4.4)).to_radians();
    (1.0 / arg.tan()) / 60.0
}

/// Minutes in one UTC day that the Sun is in each band of altitude, from one-minute samples
/// starting at 00:00 UTC (1 440 samples, each counted once).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct TwilightMinutes {
    /// Sun above 0° (altitude `> 0`).
    pub day: u32,
    /// Civil twilight: altitude in `(-6°, 0°]`.
    pub civil: u32,
    /// Nautical twilight: `(-12°, -6°]`.
    pub nautical: u32,
    /// Astronomical twilight: `(-18°, -12°]`.
    pub astronomical: u32,
    /// Night: `≤ -18°`.
    pub night: u32,
}

impl TwilightMinutes {
    /// The five bands' total: 1 440 for a whole day.
    #[must_use]
    pub const fn total(self) -> u32 {
        self.day + self.civil + self.nautical + self.astronomical + self.night
    }
}

/// The twilight table of the UTC day starting at `midnight` (a [`JulianDate`] at 00:00), at `site`
/// by the Sun series.
#[must_use]
pub fn twilight_minutes(site: Site, midnight: JulianDate) -> TwilightMinutes {
    twilight_with(site, midnight, Terms::ALL)
}

fn twilight_with(site: Site, midnight: JulianDate, terms: Terms) -> TwilightMinutes {
    let mut out = TwilightMinutes::default();
    for minute in 0..1440_u32 {
        let when = midnight.plus_seconds(f64::from(minute) * 60.0);
        let alt = sun_with(site, when, terms).0.altitude_deg;
        let band = if alt > 0.0 {
            &mut out.day
        } else if alt > -6.0 {
            &mut out.civil
        } else if alt > -12.0 {
            &mut out.nautical
        } else if alt > -18.0 {
            &mut out.astronomical
        } else {
            &mut out.night
        };
        *band += 1;
    }
    out
}

pub mod disc;
pub mod milky_way;
pub mod night;
pub mod stars;
#[cfg(test)]
mod tests;

pub use disc::{
    EXTRATERRESTRIAL_SOLAR_IRRADIANCE_W_M2, HAPKE_G, HAPKE_T, JENSEN_EARTHSHINE_MAX_W_M2,
    JENSEN_LUNAR_ALBEDO_AVG, LIMB_TABLE_LEN, LUNAR_SPECTRAL_RAMP, LimbDarkeningTable, NECKEL_LABS_P5_COEFFS,
    ROLO_FULL_MOON_ALBEDO_550, SOLAR_LUMINOUS_EFFICACY_LM_W, circle_quad_coverage, disc_solid_angle_rad,
    full_moon_toa_radiance, hapke_opposition_b, hapke_scattering_s, jensen_earthshine_w_m2,
    lommel_seeliger_phase_integral, moon_atmosphere_irradiance_over_sun, moon_surface_radiance,
    neckel_1996_u1_centre_to_mean, sun_centre_radiance, sun_uniform_radiance,
};
pub use milky_way::{
    MILKY_WAY_DESKTOP_HEIGHT, MILKY_WAY_DESKTOP_WIDTH, MILKY_WAY_GC_DEC_DEG, MILKY_WAY_GC_RA_DEG,
    MILKY_WAY_NCP_LON_DEG, MILKY_WAY_NGP_DEC_DEG, MILKY_WAY_NGP_RA_DEG, MILKY_WAY_WEB_HEIGHT,
    MILKY_WAY_WEB_WIDTH, MilkyWayControl, MilkyWayMap, MilkyWayRung, equirect_uv_to_galactic_direction,
    galactic_centre_local_position, galactic_direction_to_uv, galactic_to_icrs, icrs_to_galactic,
    icrs_to_galactic_matrix, local_to_galactic_matrix,
};
pub use night::{
    AIRGLOW_LUMINOUS_EFFICACY_LM_W, ASTRONOMICAL_NIGHT_SUN_ALTITUDE_DEG,
    BROADBAND_NIGHT_LUMINOUS_EFFICACY_LM_W, HARD_SWITCH_MINUS_18_SIN, HandoverControl,
    JENSEN_AIRGLOW_LAYER_HEIGHT_M, JENSEN_AIRGLOW_W_M2_SR, JENSEN_GALACTIC_LIGHT_W_M2_SR,
    JENSEN_INTEGRATED_STARLIGHT_W_M2_SR, JENSEN_MILKY_WAY_W_M2_SR, JENSEN_ZODIACAL_W_M2_SR, NightSky,
    astronomical_star_visibility,
};
pub use stars::{
    BRIGHT_STAR_MAGNITUDE_LIMIT, HR_SIRIUS, NAMED_STARS, StarCatalogueEntry, bright_star_catalogue,
    bv_to_temperature_k, find_star_by_hr, icrs_unit_vector, j2000_to_mean_of_date, star_flux_uw_sr,
    star_icrs_at_epoch, star_icrs_to_local_matrix, star_irradiance_no_discount_w_m2, star_irradiance_w_m2,
    star_local_position, star_local_position_no_precession, star_toa_flux_rgb_uw_sr,
    temperature_k_to_linear_srgb,
};
