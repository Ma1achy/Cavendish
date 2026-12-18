#!/usr/bin/env python3
# pyright: basic
"""Generate the IAU-grade star astrometry reference fixture (`stars_iau_ref.csv`).

Reads the 10 named stars from `crates/cav-core/src/sky/bsc5_stars.bin` (Yale BSC5,
Hoffleit & Warren 1991, public domain) and evaluates apparent topocentric `(alt, az)`
(refraction off) at `Site::BEECROFT` (`51.76 N, 1.26 W, 60 m`) across four 2026 epochs
using IAU 2006 (Capitaine et al. 2003) Fukushima-Williams precession-nutation,
IAU 2000 Earth Rotation Angle `ERA(UT1)` (`TT = UTC + 69.184 s`), and annual
stellar aberration, plus BSC5 proper motion.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN_PATH = ROOT / "crates" / "cav-core" / "src" / "sky" / "bsc5_stars.bin"
OUT_CSV = ROOT / "crates" / "cav-core" / "tests" / "fixtures" / "sky" / "stars_iau_ref.csv"

LAT_DEG = 51.76
LON_DEG = -1.26
TT_MINUS_UTC_S = 69.184
ARCSEC_TO_RAD = math.pi / (180.0 * 3600.0)

NAMED_STARS: tuple[tuple[int, str], ...] = (
    (2491, "Sirius"),
    (7001, "Vega"),
    (424, "Polaris"),
    (2061, "Betelgeuse"),
    (1713, "Rigel"),
    (5340, "Arcturus"),
    (1708, "Capella"),
    (7557, "Altair"),
    (1457, "Aldebaran"),
    (5056, "Spica"),
)

EPOCHS: tuple[tuple[str, int, int, int, int, int, float], ...] = (
    ("2026-01-15T23:00:00Z", 2026, 1, 15, 23, 0, 0.0),
    ("2026-04-15T22:00:00Z", 2026, 4, 15, 22, 0, 0.0),
    ("2026-07-15T23:00:00Z", 2026, 7, 15, 23, 0, 0.0),
    ("2026-10-15T21:00:00Z", 2026, 10, 15, 21, 0, 0.0),
)


def julian_date_parts(
    year:   int,
    month:  int,
    day:    int,
    hour:   int,
    minute: int,
    second: float,
) -> tuple[float, float]:
    """Return `(days_since_j2000_ut1, julian_centuries_tt)` for a UTC instant."""
    a = (14 - month) // 12
    y = year + 4800 - a
    m = month + 12 * a - 3
    jdn = day + (153 * m + 2) // 5 + 365 * y + y // 4 - y // 100 + y // 400 - 32045
    day_frac = (hour * 3600.0 + minute * 60.0 + second) / 86400.0
    d_ut1 = (jdn - 2451545 - 0.5) + day_frac
    d_tt = d_ut1 + TT_MINUS_UTC_S / 86400.0
    return d_ut1, d_tt / 36525.0


def mat_mul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Multiply two 3x3 matrices."""
    return [
        [sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def mat_vec(a: list[list[float]], v: tuple[float, float, float]) -> tuple[float, float, float]:
    """Multiply a 3x3 matrix by a 3-vector."""
    return (
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    )


def rot_x(angle_rad: float) -> list[list[float]]:
    """Right-handed rotation about the X axis."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return [[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]]


def rot_y(angle_rad: float) -> list[list[float]]:
    """Right-handed rotation about the Y axis."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return [[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]]


def rot_z(angle_rad: float) -> list[list[float]]:
    """Right-handed rotation about the Z axis."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]


def iau2006_nutation_dpsi_deps(t: float) -> tuple[float, float]:
    """Leading IAU 2000A/1980 nutation in longitude and obliquity, radians."""
    # Fundamental Delaunay arguments (arcsec -> rad).
    omega = (450160.398036 - 6962890.5431 * t) * ARCSEC_TO_RAD
    lsun = (1287104.79305 + 129596581.0481 * t) * ARCSEC_TO_RAD
    lmoon = (485868.249036 + 1717915923.2178 * t) * ARCSEC_TO_RAD
    f = (335779.526232 + 1739527262.8478 * t) * ARCSEC_TO_RAD
    d = (1072260.70369 + 1602961601.2090 * t) * ARCSEC_TO_RAD

    dpsi = (
        (-17.1996 - 0.01742 * t) * math.sin(omega)
        + (-1.3187 - 0.00016 * t) * math.sin(2.0 * (f - d + omega))
        + (-0.2274 - 0.00002 * t) * math.sin(2.0 * (f + omega))
        + (0.2062 + 0.00002 * t) * math.sin(2.0 * omega)
        + (0.1426 - 0.00034 * t) * math.sin(lsun)
        + (0.0712 + 0.00001 * t) * math.sin(lmoon)
    ) * ARCSEC_TO_RAD
    deps = (
        (9.2025 + 0.00089 * t) * math.cos(omega)
        + (0.5736 - 0.00031 * t) * math.cos(2.0 * (f - d + omega))
        + (0.0977 - 0.00005 * t) * math.cos(2.0 * (f + omega))
        + (-0.0895 + 0.00005 * t) * math.cos(2.0 * omega)
    ) * ARCSEC_TO_RAD
    return dpsi, deps


def iau2006_npb_matrix(t: float) -> list[list[float]]:
    """IAU 2006/2000A Fukushima-Williams frame-bias + precession + nutation matrix."""
    gamb = (-0.052928 + (10.556378 + (0.4932044 - 0.00031238 * t) * t) * t) * ARCSEC_TO_RAD
    phib = (
        84381.412819 + (-46.811015 + (0.0511268 + 0.00053289 * t) * t) * t
    ) * ARCSEC_TO_RAD
    psib = (
        -0.041775 + (5038.481484 + (1.5584175 - 0.00018522 * t) * t) * t
    ) * ARCSEC_TO_RAD
    epsa = (
        84381.406000 + (-46.836769 + (-0.0001831 + 0.00200340 * t) * t) * t
    ) * ARCSEC_TO_RAD
    dpsi, deps = iau2006_nutation_dpsi_deps(t)
    # R_x(-(epsa + deps)) * R_z(-(psib + dpsi)) * R_x(phib) * R_z(gamb)
    m = mat_mul(rot_x(phib), rot_z(gamb))
    m = mat_mul(rot_z(-(psib + dpsi)), m)
    return mat_mul(rot_x(-(epsa + deps)), m)


def annual_aberration(
    unit_icrs: tuple[float, float, float],
    t:         float,
) -> tuple[float, float, float]:
    """Apply annual aberration in the ICRS frame (circular/eccentric Earth velocity)."""
    kappa = 20.49552 * ARCSEC_TO_RAD
    g = math.radians(357.529 + 35999.0503 * t)
    lsun = math.radians(280.460 + 36000.770 * t) + 0.03342 * math.sin(g)
    eps = math.radians(23.4392911)
    # Earth velocity unit direction (perp to Earth-Sun vector in ecliptic -> ICRS).
    vx = -kappa * math.sin(lsun)
    vy = kappa * math.cos(lsun) * math.cos(eps)
    vz = kappa * math.cos(lsun) * math.sin(eps)
    ux, uy, uz = unit_icrs
    px, py, pz = ux + vx, uy + vy, uz + vz
    norm = math.sqrt(px * px + py * py + pz * pz)
    return px / norm, py / norm, pz / norm


def apparent_alt_az(
    ra_deg:  float,
    dec_deg: float,
    pm_ra:   float,
    pm_dec:  float,
    d_ut1:   float,
    t_tt:    float,
) -> tuple[float, float]:
    """Compute apparent `(alt_deg, az_deg)` at `Site::BEECROFT` (refraction off)."""
    yr = d_ut1 / 365.25
    dec_rad = math.radians(dec_deg) + pm_dec * yr * ARCSEC_TO_RAD
    cos_dec = max(abs(math.cos(math.radians(dec_deg))), 1e-6)
    ra_rad = math.radians(ra_deg) + (pm_ra / cos_dec) * yr * ARCSEC_TO_RAD
    icrs = (
        math.cos(dec_rad) * math.cos(ra_rad),
        math.cos(dec_rad) * math.sin(ra_rad),
        math.sin(dec_rad),
    )
    icrs_ab = annual_aberration(icrs, t_tt)
    # True-of-date equatorial vector.
    eq_true = mat_vec(iau2006_npb_matrix(t_tt), icrs_ab)

    # Greenwich Apparent Sidereal Time (ERA + precession-nutation in RA via equation of equinoxes).
    era_turns = (0.7790572732640 + 1.00273781191135448 * d_ut1) % 1.0
    eps0 = math.radians(23.4392911)
    dpsi, _ = iau2006_nutation_dpsi_deps(t_tt)
    # P03 polynomial for GMST - ERA (Capitaine 2003, Eq. 42, arcsec).
    gmst_minus_era = (
        0.014506 + (4612.156534 + (1.3915817 - 0.00000044 * t_tt) * t_tt) * t_tt
    ) * ARCSEC_TO_RAD
    gast_rad = era_turns * math.tau + gmst_minus_era + dpsi * math.cos(eps0)
    lst_rad = gast_rad + math.radians(LON_DEG)

    st, ct = math.sin(lst_rad), math.cos(lst_rad)
    sp, cp = math.sin(math.radians(LAT_DEG)), math.cos(math.radians(LAT_DEG))
    xh = eq_true[0] * ct + eq_true[1] * st
    yh = -eq_true[0] * st + eq_true[1] * ct
    up = xh * cp + eq_true[2] * sp
    north = -xh * sp + eq_true[2] * cp
    east = yh
    alt = math.degrees(math.asin(max(-1.0, min(1.0, up))))
    az = math.degrees(math.atan2(east, north)) % 360.0
    return alt, az


def load_bsc5_named() -> dict[int, tuple[float, float, float, float, float, float]]:
    """Read `(ra_deg, dec_deg, pm_ra, pm_dec, v_mag, b_v)` keyed by HR number."""
    data = BIN_PATH.read_bytes()
    out: dict[int, tuple[float, float, float, float, float, float]] = {}
    for offset in range(0, len(data), 28):
        hr, _flags, ra, dec, pm_ra, pm_dec, vmag, bv = struct.unpack_from("<HHffffff", data, offset)
        out[hr] = (ra, dec, pm_ra, pm_dec, vmag, bv)
    return out


def main() -> None:
    """Write `stars_iau_ref.csv`."""
    cat = load_bsc5_named()
    rows = ["epoch,hr,name,alt_deg,az_deg"]
    for label, yr, mo, dy, hr_u, mi, sc in EPOCHS:
        d_ut1, t_tt = julian_date_parts(yr, mo, dy, hr_u, mi, sc)
        for hr, name in NAMED_STARS:
            ra, dec, pm_ra, pm_dec, _vmag, _bv = cat[hr]
            alt, az = apparent_alt_az(ra, dec, pm_ra, pm_dec, d_ut1, t_tt)
            rows.append(f"{label},{hr},{name},{alt:.5f},{az:.5f}")
    OUT_CSV.parent.mkdir(parents = True, exist_ok = True)
    OUT_CSV.write_text("\n".join(rows) + "\n", encoding = "utf-8")
    print(f"Wrote {len(rows) - 1} rows to {OUT_CSV}")


if __name__ == "__main__":
    main()
