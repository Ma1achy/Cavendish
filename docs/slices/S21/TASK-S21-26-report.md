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
