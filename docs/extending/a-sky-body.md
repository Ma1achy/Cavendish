# Changing where the Sun and Moon are (the sky's clock)

**Example to read:** `cav_core::sky` (`crates/cav-core/src/sky.rs`): `SkyClock`, `sun_with`, `moon_with`;
the tests that hold it are `crates/cav-core/src/sky/tests.rs` against astropy's hourly year
(`crates/cav-core/tests/fixtures/sky/`, made by `scripts/sky_fixture.py`). The design is
`docs/research/atmosphere.md` §3 and §5.2; the record is `docs/slices/S21/TASK-S21-26-report.md`.

**One module for every reader.** The sky's Sun disc and light, the Moon's phase, twilight and (later) the
stars' sidereal turn, and the tide and frame tasks (S14), all take the Sun and Moon from `SkyClock`. Do not
write a second Sun series next to it: swap or refine what is behind it, so the sky and the tide can never
disagree about the time.

## The rules

1. **Time is two parts.** `JulianDate` keeps the whole day number and the fraction of the day; build one from
   a calendar date (`from_utc`), from parts (`from_parts`) or from the scene's clock (`plus_time`). A single
   `f64` of Julian days has a spacing of 40 µs, which is 1.7×10⁻⁷° of the Earth's turn; the test
   `k6_control_one_f64_julian_date_loses_the_second` shows the loss.
2. **Frames.** Directions are unit vectors, x east, y north, z up; azimuth is clockwise from north. The
   site's longitude is **east** positive (Oxford is −1.26°).
3. **Same bits on every platform.** Sines and cosines are `cav_core::trig` (angles in turns), the rest is
   `+ − × ÷ √`. `asin` and `atan2` appear only where a vector is turned into degrees for display.
4. **Say the accuracy.** The module states its grade (Sun 0.02°, Moon 0.1°, lit fraction 0.01). A better
   series changes the figures in `sky.rs`'s header, the table in the report and `K1` to `K3`'s tolerances
   only by a line in the slice notes saying why: tighter, never looser to pass.
5. **Every term is a control.** A series term that matters has a test that switches it off (`Terms`) and
   sees the error rise (`k1_control…`, `k2_control…`). Add the same for a new term.
6. **The oracle is regenerated only for a stated reason.** `scripts/sky_fixture.py` reads astropy; a change
   to the fixture is explained first (the lit-fraction sign is the one case so far).

## Adding a body or a better ephemeris

Add a function returning a `SkyPosition` from `(Site, JulianDate)`; put its terms in `Terms` so each can be
a control; add its oracle rows to the fixture script; write the pass criterion in the slice's report before
measuring; run `cargo test -p cav-core --lib sky`.

## What reads the Sun and Moon for the light's level

`cav_core::photometry::SkyLight::of(&clock.state())` takes the sines of the two altitudes and the Moon's phase
angle from a `SkyState`; the pre-exposure is a function of those three numbers. A better ephemeris changes the
exposure by a hair and nothing else; a new body that lights the scene (a planet, an aurora) adds its
illuminance to `SkyLight::illuminance_lux` (see [a photometric source](a-photometric-source.md)).
