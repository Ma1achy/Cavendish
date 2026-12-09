#!/usr/bin/env python3
# pyright: strict
"""Write the sky fixtures that hold `cav_core::sky` (the Sun and Moon series) to astropy.

    astropy (apparent, refraction off)  ──>  crates/cav-core/tests/fixtures/sky/*.csv

`crates/cav-core/src/sky/tests.rs` compares the series with these files. They are committed and are not
regenerated to make a test pass: a difference is explained first (TASK-S21-26, `docs/slices/S21/`).

* `hourly_2026.csv`: every hour of 2026 from 2026-01-01T00:00Z (8 760 rows): the Sun's and the Moon's
  altitude and azimuth in degrees at the site (51.76 N, 1.26 W, 60 m), and the Moon's illuminated
  fraction `(1 - cos elongation) / 2` (0 new, 1 full) from the geocentric directions of the Sun and Moon.
* `twilight_2026.csv`: for each UTC day of 2026 the minutes (one-minute samples from 00:00) the Sun is
  above 0, between 0 and -6, -6 and -12, -12 and -18 deg, and below -18, from astropy's Sun.

The committed files were written by astropy 8.0.3 with the erfa ephemeris (no download).

Usage:
    python scripts/sky_fixture.py
"""

from __future__ import annotations

from pathlib import Path

import astropy.units as u  # pyright: ignore[reportMissingTypeStubs]
import numpy as np
import numpy.typing as npt
from astropy.coordinates import AltAz, EarthLocation, get_body, get_sun  # pyright: ignore[reportMissingTypeStubs]
from astropy.time import Time  # pyright: ignore[reportMissingTypeStubs]

OUT = Path(__file__).resolve().parent.parent / "crates" / "cav-core" / "tests" / "fixtures" / "sky"
LAT_DEG = 51.76
LON_DEG = -1.26
HEIGHT_M = 60.0
START = "2026-01-01T00:00:00"


def site() -> EarthLocation:
    """The default site (the Beecroft Building, pending George)."""
    return EarthLocation(lat = LAT_DEG * u.deg, lon = LON_DEG * u.deg, height = HEIGHT_M * u.m)  # pyright: ignore[reportUnknownMemberType]


def hourly() -> None:
    """Sun, Moon and the Moon's lit fraction, hourly over 2026."""
    times = Time(START, scale = "utc") + np.arange(365 * 24) * u.hour  # pyright: ignore[reportUnknownVariableType]
    frame = AltAz(obstime = times, location = site(), pressure = 0 * u.bar)
    sun = get_sun(times).transform_to(frame)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    moon = get_body("moon", times, site()).transform_to(frame)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    sun_g = get_sun(times).cartesian.xyz.value  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    moon_g = get_body("moon", times).cartesian.xyz.value  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    cos_e: npt.NDArray[np.float64] = (sun_g * moon_g).sum(0) / np.linalg.norm(sun_g, axis = 0) / np.linalg.norm(moon_g, axis = 0)  # pyright: ignore[reportUnknownArgumentType]
    fraction = 0.5 * (1.0 - cos_e)
    rows = ["hour,sun_alt,sun_az,moon_alt,moon_az,moon_fraction"]
    for i in range(365 * 24):
        rows.append(
            f"{i},{sun.alt.deg[i]:.4f},{sun.az.deg[i]:.4f},{moon.alt.deg[i]:.4f},{moon.az.deg[i]:.4f},{fraction[i]:.5f}"  # pyright: ignore[reportUnknownMemberType]
        )
    (OUT / "hourly_2026.csv").write_text("\n".join(rows) + "\n")


def twilight() -> None:
    """Minutes per day in each band of the Sun's altitude, one-minute samples, from astropy's Sun."""
    n = 365 * 1440
    times = Time(START, scale = "utc") + np.arange(n) * u.minute  # pyright: ignore[reportUnknownVariableType]
    frame = AltAz(obstime = times, location = site(), pressure = 0 * u.bar)
    alt = np.asarray(get_sun(times).transform_to(frame).alt.deg).reshape(365, 1440)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
    rows = ["day,above_0,civil,nautical,astronomical,night"]
    for d in range(365):
        a = alt[d]
        bands = [int((a > 0).sum()), int(((a <= 0) & (a > -6)).sum()), int(((a <= -6) & (a > -12)).sum()),
                 int(((a <= -12) & (a > -18)).sum()), int((a <= -18).sum())]
        rows.append(f"{d}," + ",".join(str(b) for b in bands))
    (OUT / "twilight_2026.csv").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    OUT.mkdir(parents = True, exist_ok = True)
    hourly()
    twilight()
