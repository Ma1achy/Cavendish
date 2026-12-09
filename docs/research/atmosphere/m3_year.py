"""M3: the year at the default site, minute by minute, from the USNO series (validated in M2 to 0.01 deg)."""
import math
import numpy as np
from common import LAT_DEG, LON_DEG


def sun_alt(jd, lat_deg, lon_deg):
    D = jd - 2451545.0
    g = np.radians(357.529 + 0.98560028 * D)
    L = np.radians(280.459 + 0.98564736 * D + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g))
    e = np.radians(23.439 - 0.00000036 * D)
    ra = np.arctan2(np.cos(e) * np.sin(L), np.cos(L))
    dec = np.arcsin(np.sin(e) * np.sin(L))
    h = np.radians((280.46061837 + 360.98564736629 * D) % 360.0 + lon_deg) - ra
    lat = math.radians(lat_deg)
    return np.degrees(np.arcsin(np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(h)))


def year(lat_deg):
    jd0 = 2461041.5  # 2026-01-01 00:00 UT
    m = np.arange(365 * 1440)
    alt = sun_alt(jd0 + m / 1440.0, lat_deg, LON_DEG).reshape(365, 1440)
    return alt


alt = year(LAT_DEG)
print(f"site {LAT_DEG} N {LON_DEG} E")
print("highest altitude of the year:", round(alt.max(), 2), "| expected 90 - lat + 23.44 =", round(90 - LAT_DEG + 23.44, 2))
print("lowest altitude of the year (midwinter midnight):", round(alt.min(), 2), "| expected -(90 - lat + 23.44) =", round(-(90 - LAT_DEG + 23.44), 2))
lo = alt.min(axis=1)
print("lowest altitude per night: min over the year", round(lo.min(), 2), "max over the year", round(lo.max(), 2))
no_astro = np.where(lo > -18)[0]
no_naut = np.where(lo > -12)[0]
d0 = np.datetime64("2026-01-01")
def span(ix):
    return (str(d0 + np.timedelta64(int(ix.min()), "D")), str(d0 + np.timedelta64(int(ix.max()), "D"))) if ix.size else None
print("days with no astronomical night (sun never below -18):", no_astro.size, span(no_astro))
print("days with no nautical night (sun never below -12):", no_naut.size, span(no_naut))
print("\nminutes per day with the sun in each band (mean over the year, solstices, equinox):")
for label, i in [("year mean", None), ("21 Jun", 171), ("21 Dec", 354), ("20 Mar", 78)]:
    a = alt if i is None else alt[i:i + 1]
    def mins(lo_, hi_):
        return ((a > lo_) & (a <= hi_)).sum() / a.shape[0]
    bands = {"day>0": mins(0, 90), "civil 0..-6": mins(-6, 0), "naut -6..-12": mins(-12, -6), "astro -12..-18": mins(-18, -12), "night<-18": mins(-90, -18)}
    print(f"  {label:9s}", {k: round(v) for k, v in bands.items()}, "sum", round(sum(bands.values())))
solstice_noon = alt[171].max()
print("\ncriterion M3: solstice noon", round(solstice_noon, 2), "vs", round(90 - LAT_DEG + 23.44, 2), "->", abs(solstice_noon - (90 - LAT_DEG + 23.44)) <= 0.1)
alt2 = year(LAT_DEG + 1.0)
print("control: latitude +1 deg moves the solstice noon by", round(alt2[171].max() - solstice_noon, 2), "deg (|change| > 0.5 expected)")
