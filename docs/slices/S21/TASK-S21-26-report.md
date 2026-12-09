# TASK-S21-26: time, site and the Sun and Moon as data (T-SKY1)

Branch `task/TASK-S21-26`. Brief: `plan/tasks.yaml` TASK-S21-26; `docs/research/atmosphere.md` §3, §5.2;
measurements M2, M3, M7 in `docs/research/atmosphere/`.

## 1. Pass criteria (written 9 Dec 2026, before the module or the fixture existed)

`git log -- docs/slices/S21/TASK-S21-26-report.md` shows this section first. The oracle is astropy's apparent
position, refraction off, hourly from 2026-01-01T00:00Z for 8 760 hours at 51.76 N, 1.26 W, 60 m (the
fixture is generated once by `scripts/sky_fixture.py` and committed). Numbers below are the brief's; none is
moved after the run.

| # | Property | Pass | Control (must fail the same test) |
|---|---|---|---|
| K1 | Sun altitude and azimuth against astropy, every hour with the Sun above -12 deg | altitude within 0.05 deg; azimuth x cos(altitude) within 0.05 deg | USNO series without its `1.915 sin g` term: worst error above 0.5 deg (measured 1.67) |
| K2 | Moon altitude and azimuth against astropy while the Moon is above -2 deg | altitude and azimuth x cos(altitude) within 0.25 deg | Moon with no parallax: worst altitude error above 0.5 deg (measured 1.11) |
| K3 | Moon illuminated fraction, all hours | within 0.01 of astropy's (1 + cos elongation) / 2 (measured 0.0037) | the fraction from the Sun's longitude shifted by 10 deg misses by more than 0.01 |
| K4 | Solstice noon altitude at the site | 90 - lat + 23.44 within 0.05 deg, for the maximum over 21 Jun by one-minute sampling | site latitude off by 1 deg: the maximum moves by more than 0.9 deg |
| K5 | Twilight minutes per UTC day (Sun above 0, civil 0 to -6, nautical -6 to -12, astronomical -12 to -18, night below -18), one-minute samples | the four rows of the note's §3.3 reproduced exactly (21 Jun 987, 111, 153, 189, 0; 20 Mar 719, 78, 80, 82, 481; 21 Dec 453, 96, 86, 82, 723; year mean 724, 89, 96, 117, 413); each day's five numbers sum to 1 440; 61 days from 22 May to 21 Jul with no night; every day within 3 minutes per band of astropy | the series without the 1.915 term fails the year-mean row; a latitude off by 1 deg fails the 21 Jun row |
| K6 | Determinism | the same instant gives the same bits (`to_bits`) in two calls and from two clocks built differently (a calendar date, and the same date as two Julian-date parts split differently by whole days); the sines and cosines are `cav_core::trig`, so the same bits on every platform; the result does not depend on how the two parts of the date are split to 1e-9 deg | a clock whose date is a different part-split of the same instant, summed carelessly in one `f64` of Julian days, differs by more than 1e-9 deg at seconds-level resolution (shows why the two parts are kept) |
| K7 | Unit directions and ranges | the direction vectors have length 1 within 4 ulp; altitude in [-90, 90], azimuth in [0, 360); the Moon's phase flag (waxing or waning) follows the sign of its longitude minus the Sun's | n/a (a plain property) |

Calls recorded, not criteria: the site default is `51.76 N, 1.26 W, 60 m` pending George (`plan/PROGRESS.md`
"For George"); refraction is not applied (a separate optional function, Bennett's formula); the series is
"rendering grade" (Sun 0.02 deg, Moon 0.1 deg) and the tide task may later swap a better ephemeris behind the
same module.

## 2. What was built

`cav_core::sky` (`crates/cav-core/src/sky.rs`, tests in `sky/tests.rs`, fixtures in
`crates/cav-core/tests/fixtures/sky/`, generator `scripts/sky_fixture.py`):

- `Site` (latitude, longitude east positive, height; default `BEECROFT` 51.76 N, 1.26 W, 60 m pending George).
- `JulianDate`: a whole day number plus the day's fraction, normalised so that one instant given in any split
  is the same bits (`from_utc`, `from_parts`, `plus_seconds`, `plus_time` for the scene's `Time`).
- `SkyClock { site, when }` with `sun()`, `moon()`, `state()`: unit directions (x east, y north, z up),
  altitude and azimuth, and for the Moon the topocentric distance, disc radius, elongation, lit fraction and
  waxing flag. USNO's solar series, Jensen's lunar series with the parallax applied to an observer on a
  spheroid; sines and cosines are `cav_core::trig`, so the unit vectors are the same bits on every platform.
- `twilight_minutes` (minutes of a UTC day per band of the Sun's altitude), `refraction_deg` (Bennett,
  optional, not applied), `SUN_ANGULAR_RADIUS_RAD`.
- Documented "rendering grade" in the module header; `docs/ARCHITECTURE.md` and
  `docs/extending/a-sky-body.md` say what exists and how to change it.

No data file is used (the series are formulae, credited in the module header), so there is nothing to add to a
credits file. No scene-spec field, counter or span was added: the memtest and the profiler catalogue are
untouched.

## 3. Results (CPU, `cargo test -p cav-core --lib sky`, 17 tests, 0.2 s)

| # | Measured | Criterion | Control |
|---|---|---|---|
| K1 | Sun worst 0.0098 deg over the hours above -12 deg | within 0.05 (the module claims 0.02) | no 1.915 sin g term: 1.909 deg (> 0.5; the note's 1.67 deg was altitude only, this is the larger of altitude and azimuth) |
| K2 | Moon worst 0.099 deg (altitude and azimuth x cos alt) | within 0.25 (the module claims 0.1) | no parallax: altitude 1.110 deg (> 0.5) |
| K3 | lit fraction worst 0.0005 against astropy | within 0.01 | Sun longitude shifted by 10 deg: 0.0875 (> 0.01); published new and full Moons of 2026 dark (< 0.005) and lit (> 0.995), first quarter 0.5 within 0.02 and waxing; the waxing flag right in every one of 1 200+ hours tested |
| K4 | solstice peak 61.6754 deg, want 61.68 | within 0.05 | latitude +1 deg: -1.000 deg |
| K5 | the four rows of the note's section 3.3, the year mean 724, 89, 96, 117, 413, 61 days from 22 May to 21 Jul with no night, every day sums to 1 440, every day within 3 minutes per band of astropy | as written | no centre term fails the year mean; latitude +1 deg fails the 21 Jun row |
| K6 | the same instant in three splits (calendar, whole-day part, three days moved into the fraction) gives identical bits for the Sun and Moon | identical | one `f64` of Julian days moves the Sun by more than 1e-9 deg at some of 200 instants |
| K7 | unit vectors within 1e-15, angles in range, Moon 55 to 65 Earth radii over 2 000 instants; calendar: J2000.0, 2026-01-01 = JD 2461041.5, 2024-02-29; scene clock one span plus 10 s later | as written | unequal dates compare unequal |

## 4. Where the plan, the note and the build disagree

- **The note's lit fraction was inverted.** `m7_moon.py` computes `0.5 * (1 - cos(pi - ang))`, which is
  `(1 + cos psi) / 2` for the elongation `psi`: 1 at new Moon, 0 at full. Both the series and astropy went
  through the same formula, so its error figure (0.0037) is a fair measure of the *difference*, and the
  brief's criterion stands, but the quantity itself was the unlit fraction. Found because the waxing flag
  disagreed with the fixture on every hour, and the Moon is near full on 1 Jan 2026 where the fixture said
  0.086. The module uses `(1 - cos psi) / 2`; the fixture was written once with the wrong sign before the
  first commit of it and corrected, then checked against the published new and full Moons of 2026
  (K3). The note's section 3.4 still quotes the number; the figure that matters (the error) is unchanged.
- The Moon's measured worst error is 0.099 deg here against the note's 0.097 deg (different sidereal-time
  formula and a spheroidal observer: both are inside Jensen's own 8 arcminutes). The module claims 0.1 deg.
- The note's M2 control reported 1.67 deg (altitude); the test takes the larger of altitude and azimuth x cos
  alt and measures 1.909 deg. Both exceed the 0.5 deg criterion.
- The brief says "after S21-02 and S14-01": S14-01 (the frames task) is not merged, so the module stands
  alone in `cav-core` for it to adopt; nothing here depends on it.

## 5. Calls worth a second look

1. `sky` lives in `cav-core` (no new crate, no dependency), as a pure function of `(site, instant)`, so the
   tide task can call it without the renderer.
2. UTC is used as UT1 and leap seconds are ignored (under 0.9 s, 0.004 deg of rotation, inside the series).
3. Altitude and azimuth use the platform's `asin` and `atan2`; the unit vectors are the contract.
4. The site is still the note's from-memory figure (pending George); a wrong site by a kilometre moves the
   Sun by 0.01 deg.

## 6. For the coordinator

No GPU test or picture: this task is CPU only. Commands run and their results:
- `cargo test -p cav-core --lib sky`: 17 passed. `cargo test -p cav-core`: 396 passed, 3 failed
  (`polyhedral::linear::tests::the_linear_kernel_s_far_slope`, `voxel::cut::tests::validation_c3b_s_*`, a stale
  platform-libm fixture): the same three fail on `origin/main` in a clean worktree, so they are pre-existing.
- `cargo fmt --check` clean; `cargo clippy -p cav-core --all-targets -- -D warnings` clean. The workspace-wide
  clippy does not build here (`winit` reports the platform unsupported in this container); not caused by this change.
- `cargo test -p xtask` 72 passed, including `the_crates_depend_as_the_plan_says` (no new dependency).
- `cargo test -p cav-memtest --test spec_bounds slow_the_undo_history`: ok (no scene-spec field was added).
- `cargo xtask quick` stops at its Python step: pyright (strict, over `python/`) reports 4 errors in
  `python/tests/test_figures.py:74` (numpy `ArrayLike` partly unknown with this container's numpy), a file this
  task does not touch; `scripts/style_check.py` passes on the new script. The Rust steps after it were run by hand as above.
- Profiler: no span or counter was added, so `docs/profile/spans.md`, `COUNTER_RULES` and `prof_tests` are
  unchanged; no speed claim is made (the whole year's twilight table, 525 600 Sun evaluations, runs inside a 0.2 s test).
The validation report (`cargo xtask validate --report`) was not regenerated here (it needs the full tiers);
the sky is not registered as a `cav_validate::case!` yet, so it adds no row: the coordinator may register
`k1`/`k2`/`k3` as `sky.sun_against_astropy` and `sky.moon_against_astropy` when the report is next regenerated.
