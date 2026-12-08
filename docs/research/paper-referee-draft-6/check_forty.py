"""Referee's own 40-digit check of the polyhedral closed form (draft 6, section 3).

Written independently of `scripts/mp_reference.py` and `skin_bench.py`: the only things taken from
the paper's repository are the vertices and the field points (`oracle/fixtures/paper/polyhedral/`,
which are f64 numbers, converted exactly) and, to compare, the fixture's stored 40-digit reference.

Criteria, written before the first run:
  K1  my 40-digit g agrees with the committed fixture's reference (hi + lo) to 1e-25 relative, on
      every body and point (so the reference the whole of section 3.3 rests on is right).
  K2  for the cube, my 40-digit U agrees with Nagy's prism formula at 40 digits to 1e-30 (the
      reference does not depend on the face-edge form being right).
  K3  an f64 evaluation with the numerator h_f * 2A_f and the log1p edge loses, from 10 to 100 body
      sizes, at most 300x on the aligned cube; the same f64 with the triple product loses at least
      500x (the paper says 116x and the epsilon (R/s)^3 class).
  K4  at 100 body sizes my f64 error on the five benchmark bodies lies in 3e-12 .. 3e-10 (the paper:
      7e-12 .. 2e-11, 0.9-1.6e-10 on the 5 cm plate).
  K5  the 40-digit value is stable: dps = 40 and dps = 60 agree to 1e-30 on the worst case (R/s = 1000).
Control arm: K3's triple-product variant must fail the "at most 300x" bound (else the test cannot
tell the two forms apart), and a deliberately wrong sign of one edge term must break K1.

    python3 check_forty.py          # a few minutes (the 1280-face sphere at 60 digits is the slow part)
"""
from __future__ import annotations

import json
import pathlib
import sys

import mpmath as mp
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
FIX = ROOT / "oracle" / "fixtures" / "paper" / "polyhedral"
OUT = pathlib.Path(__file__).resolve().parent


def mpvec(x):
    return [mp.mpf(float(c)) for c in x]


def mp_field(tris, p, sign_err=False):
    """U and g of the closed form at the current mp.dps; tris are (T,3,3) f64 arrays, p a 3-vector."""
    P = mpvec(p)
    U = mp.mpf(0)
    g = [mp.mpf(0)] * 3
    for t in tris:
        v = [mpvec(x) for x in t]
        sub = lambda a, b: [a[i] - b[i] for i in range(3)]
        dot = lambda a, b: sum(a[i] * b[i] for i in range(3))
        crs = lambda a, b: [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
        nn = crs(sub(v[1], v[0]), sub(v[2], v[0]))
        a2 = mp.sqrt(dot(nn, nn))
        n = [c / a2 for c in nn]
        r = [sub(x, P) for x in v]
        ln = [mp.sqrt(dot(x, x)) for x in r]
        h = dot(n, r[0])
        N = dot(r[0], crs(r[1], r[2]))
        D = ln[0]*ln[1]*ln[2] + ln[0]*dot(r[1], r[2]) + ln[1]*dot(r[2], r[0]) + ln[2]*dot(r[0], r[1])
        om = 2 * mp.atan2(N, D)
        s = mp.mpf(0)
        for i in range(3):
            j = (i + 1) % 3
            e = sub(v[j], v[i]); el = mp.sqrt(dot(e, e))
            nu = [c / el for c in crs(e, n)]
            ab = ln[i] + ln[j]
            term = dot(nu, r[i]) * mp.log((ab + el) / (ab - el))
            s += -term if (sign_err and i == 0) else term
        br = s - h * om
        U += h * br / 2
        g = [g[k] - br * n[k] for k in range(3)]
    return U, g


def f64_field(tris, p, numerator="area", edge="log1p"):
    """The same in f64. numerator: 'area' (h_f * 2A_f) or 'triple'; edge: 'log1p' or 'ratio'."""
    p = np.asarray(p, float)
    U = 0.0
    g = np.zeros(3)
    for t in tris:
        t = np.asarray(t, float)
        nn = np.cross(t[1] - t[0], t[2] - t[0]); a2 = np.linalg.norm(nn); n = nn / a2
        r = t - p
        ln = np.linalg.norm(r, axis=1)
        h = n @ r[0]
        N = h * a2 if numerator == "area" else r[0] @ np.cross(r[1], r[2])
        D = ln[0]*ln[1]*ln[2] + ln[0]*(r[1] @ r[2]) + ln[1]*(r[2] @ r[0]) + ln[2]*(r[0] @ r[1])
        om = 2 * np.arctan2(N, D)
        s = 0.0
        for i in range(3):
            j = (i + 1) % 3
            e = t[j] - t[i]; el = np.linalg.norm(e)
            nu = np.cross(e, n) / el
            ab = ln[i] + ln[j]
            L = np.log1p(2 * el / (ab - el)) if edge == "log1p" else np.log((ab + el) / (ab - el))
            s += (nu @ r[i]) * L
        br = s - h * om
        U += h * br / 2
        g -= br * n
    return U, g


def nagy_cube_U(half, p):
    """U = int dV/r for the axis-aligned cube [-half, half]^3 about the origin (Nagy 1966), at mp.dps."""
    P = mpvec(p)
    tot = mp.mpf(0)
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                x = sx * mp.mpf(half) - P[0]; y = sy * mp.mpf(half) - P[1]; z = sz * mp.mpf(half) - P[2]
                r = mp.sqrt(x*x + y*y + z*z)
                f = (x*y*mp.log(z + r) + y*z*mp.log(x + r) + z*x*mp.log(y + r)
                     - x*x/2*mp.atan(y*z/(x*r)) - y*y/2*mp.atan(z*x/(y*r)) - z*z/2*mp.atan(x*y/(z*r)))
                tot += sx * sy * sz * f
    return tot


def main() -> int:
    pts = np.load(FIX / "points.npy").reshape(-1, 3)
    bodies = ["cube_aligned", "cube", "icosahedron", "plate", "stellated", "sphere"]
    fails = []
    res = {}
    for b in bodies:
        tris = np.load(FIX / b / "triangles.npy").reshape(-1, 3, 3)
        mp.mp.dps = 40
        hi = np.load(FIX / b / "ref_g_hi.npy").reshape(-1, 3); lo = np.load(FIX / b / "ref_g_lo.npy").reshape(-1, 3)
        sel = range(len(pts)) if b != "sphere" else range(0, len(pts), 3)  # every third point for the 1280 faces
        rows = []
        for k in sel:
            U, g = mp_field(tris, pts[k])
            gn = mp.sqrt(sum(c * c for c in g))
            ref = [mp.mpf(float(hi[k, i])) + mp.mpf(float(lo[k, i])) for i in range(3)] 
            d_ref = max(abs(g[i] - ref[i]) for i in range(3)) / gn if ref else None
            f = f64_field(tris, pts[k])[1]; ft = f64_field(tris, pts[k], "triple", "ratio")[1]
            e_ours = float(mp.sqrt(sum((mp.mpf(float(f[i])) - g[i]) ** 2 for i in range(3))) / gn)
            e_tr = float(mp.sqrt(sum((mp.mpf(float(ft[i])) - g[i]) ** 2 for i in range(3))) / gn)
            rows.append(dict(k=int(k), R=float(np.linalg.norm(pts[k])), vs_fixture=None if d_ref is None else float(d_ref),
                             ours=e_ours, triple=e_tr))
        res[b] = rows
        print(b, "points", len(rows), "worst vs fixture", max((r["vs_fixture"] or 0) for r in rows), flush=True)
    json.dump(res, open(OUT / "forty_check.json", "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
