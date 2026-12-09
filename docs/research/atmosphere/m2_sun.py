"""M2: low-precision sun positions against astropy, hourly over 2026 at the default site, refraction off."""
import math
import numpy as np
from astropy.time import Time
from astropy.coordinates import EarthLocation, AltAz, get_sun
import astropy.units as u
from common import *

t0 = Time("2026-01-01T00:00:00", scale="utc")
hours = np.arange(0, 365 * 24)
times = t0 + hours * u.hour
loc = EarthLocation(lat=LAT_DEG * u.deg, lon=LON_DEG * u.deg, height=HEIGHT_M * u.m)
truth = get_sun(times).transform_to(AltAz(obstime=times, location=loc, pressure=0 * u.bar))
alt_t, az_t = truth.alt.deg, truth.az.deg
jd = times.jd
D = jd - 2451545.0
lat, lon = math.radians(LAT_DEG), math.radians(LON_DEG)


def horizon(ra, dec, gmst_deg):
    h = np.radians(gmst_deg) + lon - ra
    sin_alt = np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(h)
    alt = np.arcsin(sin_alt)
    az = np.arctan2(-np.sin(h) * np.cos(dec), np.cos(lat) * np.sin(dec) - np.sin(lat) * np.cos(dec) * np.cos(h))
    return np.degrees(alt), np.degrees(az) % 360.0


gmst = (280.46061837 + 360.98564736629 * D) % 360.0


def usno(drop_centre=False):
    g = np.radians(357.529 + 0.98560028 * D)
    q = 280.459 + 0.98564736 * D
    L = np.radians(q + (0 if drop_centre else 1.915 * np.sin(g) + 0.020 * np.sin(2 * g)))
    e = np.radians(23.439 - 0.00000036 * D)
    ra = np.arctan2(np.cos(e) * np.sin(L), np.cos(L))
    dec = np.arcsin(np.sin(e) * np.sin(L))
    return horizon(ra, dec, gmst)


def jensen():
    T = D / 36525.0
    M = 6.24 + 628.302 * T
    lam = 4.895048 + 628.331951 * T + (0.033417 - 0.000084 * T) * np.sin(M) + 0.000351 * np.sin(2 * M)
    eps = 0.409093 - 0.000227 * T
    ra = np.arctan2(np.cos(eps) * np.sin(lam), np.cos(lam))
    dec = np.arcsin(np.sin(eps) * np.sin(lam))
    return horizon(ra, dec, gmst)


def err(name, alt, az):
    mask = alt_t > -12
    da = alt - alt_t
    dz = (az - az_t + 180) % 360 - 180
    dz_eff = dz * np.cos(np.radians(alt_t))  # angle on the sky
    print(f"{name:34s} max|dalt|={np.abs(da[mask]).max():.4f} deg  rms={np.sqrt((da[mask]**2).mean()):.4f}  "
          f"max|daz*cos(alt)|={np.abs(dz_eff[mask]).max():.4f} deg")
    return max(np.abs(da[mask]).max(), np.abs(dz_eff[mask]).max())


a = err("USNO approximate solar coordinates", *usno())
b = err("Jensen 2001 appendix", *jensen())
c = err("control: USNO without 1.915 sin g", *usno(True))
print("criterion M2 (both within 0.05 deg):", a <= 0.05 and b <= 0.05, "| control exceeds 0.5 deg:", c > 0.5)
