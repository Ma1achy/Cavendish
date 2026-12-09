"""M7: Jensen (2001) Moon series against astropy, hourly over 2026 at the default site."""
import math
import warnings
import numpy as np
from astropy.time import Time
from astropy.coordinates import EarthLocation, AltAz, get_body, get_sun
import astropy.units as u
from common import LAT_DEG, LON_DEG, HEIGHT_M

warnings.simplefilter("ignore")
t0 = Time("2026-01-01T00:00:00", scale="utc")
times = t0 + np.arange(0, 365 * 24) * u.hour
loc = EarthLocation(lat=LAT_DEG * u.deg, lon=LON_DEG * u.deg, height=HEIGHT_M * u.m)
frame = AltAz(obstime=times, location=loc, pressure=0 * u.bar)
moon = get_body("moon", times, loc).transform_to(frame)
sun_gcrs = get_sun(times)
moon_gcrs = get_body("moon", times)
D = times.jd - 2451545.0
T = D / 36525.0
lat, lon = math.radians(LAT_DEG), math.radians(LON_DEG)


def series(parallax=True):
    l0 = 3.8104 + 8399.7091 * T
    m0 = 2.3554 + 8328.6911 * T
    m = 6.2300 + 628.3019 * T
    f = 1.6280 + 8433.4663 * T
    d = 5.1985 + 7771.3772 * T
    s, c = np.sin, np.cos
    lam = (l0 + 0.1098 * s(m0) + 0.0222 * s(2 * d - m0) + 0.0115 * s(2 * d) + 0.0037 * s(2 * m0) - 0.0032 * s(m) - 0.0020 * s(2 * f)
           + 0.0010 * s(2 * d - 2 * m0) + 0.0010 * s(2 * d - m - m0) + 0.0009 * s(2 * d + m0) + 0.0008 * s(2 * d - m)
           + 0.0007 * s(m0 - m) - 0.0006 * s(d) - 0.0005 * s(m + m0))
    beta = (0.0895 * s(f) + 0.0049 * s(m0 + f) + 0.0048 * s(m0 - f) + 0.0030 * s(2 * d - f) + 0.0010 * s(2 * d + f - m0)
            + 0.0008 * s(2 * d - f - m0) + 0.0006 * s(2 * d + f))
    pi_ = (0.016593 + 0.000904 * c(m0) + 0.000166 * c(2 * d - m0) + 0.000137 * c(2 * d) + 0.000049 * c(2 * m0)
           + 0.000015 * c(2 * d + m0) + 0.000009 * c(2 * d - m))
    r = 1.0 / pi_  # Earth radii
    x = r * np.cos(lam) * np.cos(beta)
    y = r * np.sin(lam) * np.cos(beta)
    z = r * np.sin(beta)
    eps = 0.409093 - 0.000227 * T
    ye = y * np.cos(eps) - z * np.sin(eps)
    ze = y * np.sin(eps) + z * np.cos(eps)
    xe = x
    lmst = (4.894961 + 230121.675315 * T + lon)
    # equatorial -> local: hour angle rotation about the pole, then tilt by latitude
    xh = xe * np.cos(lmst) + ye * np.sin(lmst)
    yh = -xe * np.sin(lmst) + ye * np.cos(lmst)
    zh = ze
    # (east, north, up): north = x', up along latitude
    up = xh * np.cos(lat) + zh * np.sin(lat)
    north = -xh * np.sin(lat) + zh * np.cos(lat)
    east = yh  # y' = -x sin(L) + y cos(L) is the direction of increasing right ascension, i.e. east
    if parallax:
        up = up - 1.0
    alt = np.degrees(np.arctan2(up, np.hypot(east, north)))
    az = np.degrees(np.arctan2(east, north)) % 360
    return alt, az, lam, beta


alt, az, lam, beta = series()
mask = moon.alt.deg > -2
da = alt - moon.alt.deg
dz = ((az - moon.az.deg + 180) % 360 - 180) * np.cos(np.radians(moon.alt.deg))
print(f"topocentric (Moon above -2 deg, {mask.sum()} hours): max|dalt| = {np.abs(da[mask]).max():.3f} deg, rms {np.sqrt((da[mask] ** 2).mean()):.3f}; max|daz cos alt| = {np.abs(dz[mask]).max():.3f} deg")
alt_np, _, _, _ = series(parallax=False)
dn = alt_np - moon.alt.deg
print(f"control, parallax left out: max|dalt| = {np.abs(dn[mask]).max():.3f} deg (> 0.5 expected)")

# phase: geocentric elongation from the series' ecliptic longitude vs astropy
sun_lon = np.radians(sun_gcrs.transform_to("geocentrictrueecliptic").lon.deg)
elong = (lam - sun_lon)
k_series = 0.5 * (1 - np.cos(np.pi - np.arccos(np.cos(beta) * np.cos(elong))))  # fraction lit = (1 + cos(elongation_angle))/2
# astropy: elongation angle between geocentric sun and moon directions
cs, cm = sun_gcrs.cartesian.xyz.value, moon_gcrs.cartesian.xyz.value
ang = np.arccos(np.clip((cs * cm).sum(0) / np.linalg.norm(cs, axis=0) / np.linalg.norm(cm, axis=0), -1, 1))
k_true = 0.5 * (1 - np.cos(np.pi - ang))
print(f"illuminated fraction: max |series - astropy| = {np.abs(k_series - k_true).max():.4f}  (full moon k=1, new k=0)")
ok = np.abs(da[mask]).max() <= 0.25 and np.abs(dz[mask]).max() <= 0.25 and np.abs(k_series - k_true).max() <= 0.01
print("criterion M7 met:", ok)
