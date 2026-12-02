#!/usr/bin/env python3
"""Writes crates/cav-core/src/analytic/fixtures.txt: 50-digit references for the analytic bodies.

TASK-S5-07 (docs/slices/S29.md rows B2 and B3). The references are the research note's own
(docs/research/s29-analytic-bodies/reference.py: 50-digit `decimal` arithmetic on the exact binary
values of the f64 inputs, each by a different reduction from the kernel it checks):

    ring        graded Gauss quadrature of the quarter-period integral (not the AGM)
    ellipsoid   Kellogg's integral, substituted to be analytic (not R_F, R_D)
    rod         the logarithm as written, at 50 digits
    sheet       Werner & Scheeres eq. (8) at 50 digits
    disc        the on-axis closed form, and rings summed over the radius
    cylinder    Na et al. (2015) eq. (4) on the axis; rings summed over the cross-section off it
    cone, torus the on-axis 1-D integral; rings summed over the cross-section off it

`g` is a sixth-order central difference of the 50-digit `U` at a step of 2^-24, from points whose
coordinates are dyadic (so the displaced points are exact floats): its truncation is far below
1e-19 at the distances used. Run from anywhere; only the standard library. The file's SHA-256 and
FNV-1a are printed; the Rust test pins the FNV-1a (a hand edit fails it).

    python3 scripts/analytic_fixtures.py
"""

from __future__ import annotations

import hashlib
import math
import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "docs" / "research" / "s29-analytic-bodies"))
import reference as R  # noqa: E402

D = Decimal
OUT = ROOT / "crates" / "cav-core" / "src" / "analytic" / "fixtures.txt"
H = 2.0 ** -24

lines: list[str] = []


def fmt(x: Decimal) -> str:
    return format(x, ".30e")


def num(v: float) -> str:
    return repr(float(v))


def record(kind: str, label: str, inputs: dict[str, list[float]], outputs: dict[str, Decimal]) -> None:
    ins = " ".join(f"{k}=" + ",".join(num(x) for x in v) for k, v in inputs.items())
    outs = " ".join(f"{k}={fmt(v)}" for k, v in outputs.items())
    lines.append(f"{kind} {label} | {ins} | {outs}")


def gradient(f, p: list[float], axes: list[int]) -> list[Decimal]:
    """Sixth-order central difference of f at p along the given axes, step H."""
    out = []
    for i in axes:
        def at(k: int) -> Decimal:
            q = list(p)
            q[i] = p[i] + k * H
            return f(*q)
        d = (45 * (at(1) - at(-1)) - 9 * (at(2) - at(-2)) + (at(3) - at(-3))) / (60 * D(H))
        out.append(d)
    return out


def dyadic(x: float, bits: int = 20) -> float:
    return round(x * 2 ** bits) / 2 ** bits


# --- ring, a = 1 ----------------------------------------------------------------------------------
RING = [("generic", 1.5, 0.7), ("near_axis", 2.0 ** -10, 0.5), ("plane_inside", 0.5, 0.0),
        ("plane_outside", 2.0, 0.0),
        ("axis", 0.0, 0.75), ("e-3", 1.0 + 2.0 ** -10, 0.0), ("e-6", 1.0, 2.0 ** -20),
        ("e-9", 1.0, 2.0 ** -30), ("far10", 6.0, 8.0), ("far1e3", 600.0, 800.0),
        ("far1e5", 60000.0, 80000.0),
        ("far1e6", 600000.0, 800000.0)]
for label, rho, z in RING:
    u = R.ring_u(1.0, rho, z, 60)
    outs = {"U": u}
    if label in ("generic", "near_axis", "plane_inside", "plane_outside", "axis", "e-3", "far10"):
        gr, gz = (gradient(lambda r, zz: R.ring_u(1.0, r, zz, 60), [rho, z], [0, 1])
                  if rho > 0 else (D(0), None))
        if rho == 0:
            gz = gradient(lambda zz: R.ring_u(1.0, 0.0, zz, 60), [z], [0])[0]
        outs["gr"], outs["gz"] = gr, gz
    record("ring", label, {"a": [1.0], "rho": [rho], "z": [z]}, outs)

# --- ellipsoid (3, 2, 1) --------------------------------------------------------------------------
AX = [3.0, 2.0, 1.0]
ELL = [("centre", [0.0, 0.0, 0.0]), ("inside", [1.0, 0.5, 0.25]),
       ("in1e-9", [3.0 * (1 - 1e-9), 0.0, 0.0]), ("out1e-9", [3.0 * (1 + 1e-9), 0.0, 0.0]),
       ("axis_z", [0.0, 0.0, 1.5]), ("generic", [1.25, 0.75, 1.875]), ("far10", [4.8, 6.0, 6.4]),
       ("far1e3", [480.0, 600.0, 640.0]), ("far1e6", [480000.0, 600000.0, 640000.0]),
       ("sphere_like_far", [1e5, 0.0, 0.0])]
for label, p in ELL:
    u, g = R.ellipsoid(AX, p, 60)
    record("ellipsoid", label, {"axes": AX, "p": p}, {"U": u, "gx": g[0], "gy": g[1], "gz": g[2]})

# --- rod -------------------------------------------------------------------------------------------
A, B = [0.125, -0.25, 0.375], [0.625, 0.375, 0.875]
ab = [B[i] - A[i] for i in range(3)]
length = math.sqrt(sum(c * c for c in ab))
u_hat = [c / length for c in ab]
# a unit vector across the rod
cross = [u_hat[1] * 1.0 - u_hat[2] * 0.0, u_hat[2] * 0.0 - u_hat[0] * 1.0, 0.0]
cn = math.sqrt(sum(c * c for c in cross))
across = [c / cn for c in cross]
mid = [0.5 * (A[i] + B[i]) for i in range(3)]


def off(base, direction, d):
    return [base[i] + d * direction[i] for i in range(3)]


ROD = [("broadside_1e-2", off(mid, across, 1e-2)), ("broadside_1e-5", off(mid, across, 1e-5)),
       ("broadside_1e-8", off(mid, across, 1e-8)), ("broadside_1e-10", off(mid, across, 1e-10)),
       ("beyond_end_1e-6", off(B, u_hat, 1e-6)), ("beside_end_1e-7", off(B, across, 1e-7)),
       ("generic", [0.75, 0.5, -0.25]), ("far1e3", [480.0, 600.0, 640.0]),
       ("far1e5", [48000.0, 60000.0, 64000.0]),
       ("far1e6", [480000.0, 600000.0, 640000.0]), ("far_axis_1e6", off(mid, u_hat, 1e6))]
for label, p in ROD:
    record("rod", label, {"a": A, "b": B, "p": p}, {"U": R.rod_u(A, B, p)})
for label, p in [("generic", [0.75, 0.5, -0.25]), ("near", [0.375, 0.0625, 0.5])]:
    g = gradient(lambda x, y, z: R.rod_u(A, B, [x, y, z]), p, [0, 1, 2])
    record("rod_g", label, {"a": A, "b": B, "p": p}, {"gx": g[0], "gy": g[1], "gz": g[2]})

# --- an axis-aligned rod (the research note's setting): every digit to 1e-10 of the rod ------------
for label, d in [("1e-2", 1e-2), ("1e-5", 1e-5), ("1e-8", 1e-8), ("1e-10", 1e-10)]:
    p = [0.125, d, 0.0]
    record("rod_axis", f"broadside_{label}", {"a": [-0.5, 0.0, 0.0], "b": [0.5, 0.0, 0.0], "p": p},
           {"U": R.rod_u([-0.5, 0.0, 0.0], [0.5, 0.0, 0.0], p)})
for label, p in [("beyond_end_1e-6", [0.5 + 1e-6, 0.0, 0.0]), ("beside_end_1e-7", [0.5, 1e-7, 0.0]),
                 ("far1e5", [1e5, 0.0, 0.0])]:
    record("rod_axis", label, {"a": [-0.5, 0.0, 0.0], "b": [0.5, 0.0, 0.0], "p": p},
           {"U": R.rod_u([-0.5, 0.0, 0.0], [0.5, 0.0, 0.0], p)})

# --- sheets: a square and a regular pentagon -------------------------------------------------------
SQUARE = [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]]
PENTAGON = [[math.cos(2 * math.pi * k / 5), math.sin(2 * math.pi * k / 5), 0.0] for k in range(5)]
SHEET_PTS = [("above", [0.25, 0.125, 0.5]), ("beside", [1.5, 0.25, 0.125]),
             ("off_plane_1e-7", [0.25, 0.125, 1e-7]), ("on_sheet", [0.25, 0.125, 0.0]),
             ("below", [-2.0, 1.0, -3.0]), ("corner_beyond", [1.0, 1.0, 1e-6]),
             ("r10", [4.8, 6.0, 6.4]), ("r100", [48.0, 60.0, 64.0]), ("r1e3", [480.0, 600.0, 640.0])]
for name, verts in (("square", SQUARE), ("pentagon", PENTAGON)):
    for label, p in SHEET_PTS:
        if label in ("on_sheet", "corner_beyond") and name == "pentagon":
            continue
        record("sheet", f"{name}_{label}", {"verts": [c for v in verts for c in v], "p": p},
               {"U": R.polygon_u(verts, p)})
    for label, p in [("above", [0.25, 0.125, 0.5]), ("beside", [1.5, 0.25, 0.125])]:
        g = gradient(lambda x, y, z: R.polygon_u(verts, [x, y, z]), p, [0, 1, 2])
        record("sheet_g", f"{name}_{label}", {"verts": [c for v in verts for c in v], "p": p},
               {"gx": g[0], "gy": g[1], "gz": g[2]})

# --- disc and annulus ----------------------------------------------------------------------------


def disc_axis(a: float, z: float) -> Decimal:
    a_, z_ = R.dec(a), R.dec(z)
    return 2 * R.pi() * ((a_ * a_ + z_ * z_).sqrt() - abs(z_))


def disc_rings(inner: float, outer: float, rho: float, z: float, n: int = 60) -> Decimal:
    i_, o_, r_, z_ = R.dec(inner), R.dec(outer), R.dec(rho), R.dec(z)
    f = lambda s: 2 * R.pi() * s / R.agm(((s - r_) ** 2 + z_ * z_).sqrt(),
                                         ((s + r_) ** 2 + z_ * z_).sqrt())
    return R.integrate(f, i_, o_, n, r_, max(abs(z_), D(10) ** -30))


for z in (1.0, 2.0 ** -10, 2.0 ** -20, 1000.0):
    record("disc", f"axis_{z:g}", {"inner": [0.0], "outer": [1.0], "rho": [0.0], "z": [z]},
           {"U": disc_axis(1.0, z)})
for inner in (0.0, 0.4):
    for label, rho, z in [("rim_above", 1.0, 2.0 ** -20), ("plane_outside", 2.0, 0.0),
                          ("inside", 0.5, 0.25), ("generic", 1.5, 0.375), ("plane_inside", 0.75, 0.0)]:
        if inner > 0 and label == "inside":
            rho = 0.75
        u = disc_rings(inner, 1.0, rho, z)
        outs = {"U": u}
        if label in ("generic", "inside"):
            gr, gz = gradient(lambda r, zz: disc_rings(inner, 1.0, r, zz, 40), [rho, z], [0, 1])
            outs["gr"], outs["gz"] = gr, gz
        record("disc", f"in{inner:g}_{label}",
               {"inner": [inner], "outer": [1.0], "rho": [rho], "z": [z]}, outs)

# --- cylinder a = L = 1 (z in [-1/2, 1/2]) -------------------------------------------------------
for label, z in [("axis_above", 1.0), ("axis_1e-6", 0.5 + 2.0 ** -20), ("axis_inside", -0.5 + 0.25),
                 ("axis_far", 1000.0)]:
    u = R.cylinder_axis_u(1.0, -0.5, 0.5, z)
    gz = gradient(lambda zz: R.cylinder_axis_u(1.0, -0.5, 0.5, zz), [z], [0])[0] if abs(z) < 10 else None
    outs = {"U": u}
    if gz is not None:
        outs["gz"] = gz
    record("cylinder", label, {"a": [1.0], "l": [1.0], "rho": [0.0], "z": [z]}, outs)
for label, rho, z in [("off_a", 1.5, 0.5), ("off_b", 0.5, 0.625), ("wall_out_0.0625", 1.0625, 0.25),
                      ("wall_out_0.125", 1.125, 0.25), ("below", 0.75, -0.75)]:
    record("cylinder", label, {"a": [1.0], "l": [1.0], "rho": [rho], "z": [z]},
           {"U": R.cylinder_u(1.0, -0.5, 0.5, rho, z, 110)})

# --- cone a = 1, h = 2 (base z = -1, apex z = +1) ------------------------------------------------
for label, z in [("axis_above", 1.5), ("axis_past_apex_1e-6", 1.0 + 2.0 ** -20), ("axis_inside", 0.0),
                 ("axis_below_base", -2.0)]:
    graded = label == "axis_past_apex_1e-6"
    u = R.cone_axis_u(1.0, -1.0, 2.0, z, 80, graded)
    gz = (gradient(lambda zz: R.cone_axis_u(1.0, -1.0, 2.0, zz, 80, graded), [z], [0])[0]
          if graded is False else None)
    outs = {"U": u}
    if gz is not None:
        outs["gz"] = gz
    record("cone", label, {"a": [1.0], "h": [2.0], "rho": [0.0], "z": [z]}, outs)
for label, rho, z in [("off_a", 1.25, 0.0), ("off_b", 1.0, -0.5), ("above_apex", 0.25, 1.5)]:
    record("cone", label, {"a": [1.0], "h": [2.0], "rho": [rho], "z": [z]},
           {"U": R.cone_u(1.0, -1.0, 2.0, rho, z, 60)})

# --- torus R = 1, b = 0.4 ------------------------------------------------------------------------
for label, z in [("axis_centre", 0.0), ("axis_z0.5", 0.5), ("axis_far", 100.0)]:
    u = R.torus_axis_u(1.0, 0.4, z, 80)
    outs = {"U": u}
    if z < 10:
        outs["gz"] = gradient(lambda zz: R.torus_axis_u(1.0, 0.4, zz, 80), [z], [0])[0]
    record("torus", label, {"big_r": [1.0], "b": [0.4], "rho": [0.0], "z": [z]}, outs)
for label, rho, z in [("off_a", 2.0, 0.25), ("hole", 0.25, 0.25), ("above_tube", 1.0, 0.625)]:
    record("torus", label, {"big_r": [1.0], "b": [0.4], "rho": [rho], "z": [z]},
           {"U": R.torus_u(1.0, 0.4, rho, z, 80)})


# --- the arm difference at distance: rounding against R (note section 4.7) ----------------------
# U(P + G z) - U(P) for G = 1 m, P = R (0.48, 0.6, 0.64), three bodies of size 1-3 m.
TORUS_BIG, TORUS_SMALL = 2.0, 0.8
for r in (3.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0):
    p = [r * 0.48, r * 0.6, r * 0.64]
    q = [p[0], p[1], p[2] + 1.0]
    u0, _ = R.ellipsoid(AX, p, 60)
    u1, _ = R.ellipsoid(AX, q, 60)
    record("delta_ellipsoid", f"r{r:g}", {"axes": AX, "p": p}, {"dU": u1 - u0})
    a, b = R.polygon_u(SQUARE, p), R.polygon_u(SQUARE, q)
    record("delta_sheet", f"r{r:g}", {"verts": [c for v in SQUARE for c in v], "p": p}, {"dU": b - a})
    rho0, rho1 = math.sqrt(p[0] * p[0] + p[1] * p[1]), math.sqrt(q[0] * q[0] + q[1] * q[1])
    a = R.torus_u(TORUS_BIG, TORUS_SMALL, rho0, p[2], 40)
    b = R.torus_u(TORUS_BIG, TORUS_SMALL, rho1, q[2], 40)
    record("delta_torus", f"r{r:g}", {"big_r": [TORUS_BIG], "b": [TORUS_SMALL], "p": p}, {"dU": b - a})

text = ("# Generated by scripts/analytic_fixtures.py (TASK-S5-07): "
        "50-digit references for the analytic bodies.\n"
        "# kind label | inputs | outputs (U positive, g = grad U). Do not edit by hand.\n"
        + "\n".join(lines) + "\n")
OUT.write_text(text)
fnv = 0xCBF29CE484222325
for byte in text.encode():
    fnv = ((fnv ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
print(f"{len(lines)} records; sha256 {hashlib.sha256(text.encode()).hexdigest()}; fnv1a {fnv:#018x}")
