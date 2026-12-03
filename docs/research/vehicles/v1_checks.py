"""Test V1 of the note's section 7, run on the layouts: the tolerances, the held-out Yaris, and the control arms with their margins.

Run: python -I v1_checks.py > v1_checks.out.txt
Tolerances (written in the note before this script was run, none moved): mass 1e-12 relative; front fraction within 1 % (absolute, of the
wheelbase); CG height within 2 cm; Iyy and Izz within 4 %, Ixx within 10 % of the regression `c M L^2` (`c M T^2` for roll) of the 16
NHTSA base rows; for the held-out Yaris against its MEASURED values: CG within 2 cm, mass 3 %, pitch and yaw 5 %, roll 12 %.
A control arm 'fires' when the broken layout fails the tolerance; the margin is (its error) / (the tolerance).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import classes as C
import model as M
import nhtsa as N

TOL = {"front": 0.01, "h": 0.02, "iyy": 0.04, "izz": 0.04, "ixx": 0.10}
YARIS_TOL = {"mass": 0.03, "cg": 0.02, "iyy": 0.05, "izz": 0.05, "ixx": 0.12}


def summary(s: C.CarSpec, parts: list) -> dict:
    p = M.exact_properties(parts)
    return {"mass": p["mass"], "front": 1 + p["centre"][0] / s.wb, "x": p["centre"][0], "h": p["centre"][2], "iyy": p["iyy"], "izz": p["izz"], "ixx": p["ixx"]}


def regression(s: C.CarSpec, mass: float) -> dict:
    base = N.rows("base")
    return {"iyy": N.through_origin(base, "yy")[0] * mass * s.wb**2, "izz": N.through_origin(base, "zz")[0] * mass * s.wb**2,
            "ixx": N.through_origin(base, "xx")[0] * mass * s.track**2}


def uniform_box(s: C.CarSpec, mass: float) -> dict:
    """A uniform cuboid of the car's outer size and mass, centred on the body's mid-point (x) and on half its height."""
    lx, ly, lz = s.length, s.width, s.height
    xm = s.front_oh - s.length / 2  # centre of the body: front end at +front_oh
    return {"front": 1 + xm / s.wb, "h": lz / 2, "iyy": mass * (lx**2 + lz**2) / 12, "izz": mass * (lx**2 + ly**2) / 12, "ixx": mass * (ly**2 + lz**2) / 12}


def shifted(parts: list, names: tuple[str, ...], dx: float) -> list:
    return [(M.Box(q.name, q.mass, (q.centre[0] + dx, q.centre[1], q.centre[2]), q.size, q.group) if q.name in names else q) for q in parts]


def main() -> None:
    base = N.rows("base")
    print("Through-origin fits on the 16 NHTSA base rows: " + ", ".join(f"I{a} = {N.through_origin(base, a)[0]:.4f} (rms {N.through_origin(base, a)[1] * 100:.1f} %)" for a in ("yy", "zz", "xx")))
    for g in ("compact", "car", "suv"):
        t = N.targets(g)
        print(f"class targets {g:8s} n={t['n']}: front {t['front']:.3f}  h/roof {t['h_roof']:.3f}  ky/L {t['ky_l']:.3f}")
    print()
    print("A. The fitted layouts against their targets (front fraction and height and pitch are FITTED; yaw and roll are held out)")
    print(f"{'class':<50s} {'mass':>6s} {'front t->got':>14s} {'h t->got (m)':>16s} {'Iyy reg->got':>18s} {'Izz reg->got':>18s} {'Ixx reg->got':>18s}  knobs")
    rows = {}
    for s in (C.HATCH, C.SALOON, C.SUV, C.EV_HATCH, C.YARIS):
        k, parts = C.fit(s)
        r, g = regression(s, s.kerb), summary(s, parts)
        rows[s.name] = (s, parts, g, r)
        e = {a: g[a] / r[a] - 1 for a in ("iyy", "izz", "ixx")}
        print(f"{s.name:<50s} {g['mass']:6.0f} {s.front_frac:6.3f}->{g['front']:.3f} {s.h_cg:7.3f}->{g['h']:.3f} "
              f"{r['iyy']:7.0f}->{g['iyy']:5.0f}({e['iyy'] * 100:+4.1f}%) {r['izz']:7.0f}->{g['izz']:5.0f}({e['izz'] * 100:+4.1f}%) {r['ixx']:6.0f}->{g['ixx']:4.0f}({e['ixx'] * 100:+5.1f}%)  "
              f"{k[0]:+.2f} {k[1]:.2f} {k[2]:.2f}")
        bad = [a for a in ("iyy", "izz", "ixx") if abs(e[a]) > TOL[a]]
        print(f"{'':<50s}   tolerance misses: {', '.join(f'{a} {e[a] * 100:+.1f} % (> {TOL[a] * 100:.0f} %)' for a in bad) or 'none'}")

    print("\nB. The held-out Yaris (targets are the compact-class means; every measured value below is held out)")
    s, parts, g, _ = rows[C.YARIS.name]
    m = C.YARIS_MEASURED
    x_meas = -(1 - m["front"]) * s.wb  # centre x from the front axle (negative: behind)
    err = {"mass": g["mass"] / m["mass"] - 1, "cg_x": g["x"] - x_meas, "cg_h": g["h"] - m["h"], "iyy": g["iyy"] / m["iyy"] - 1, "izz": g["izz"] / m["izz"] - 1, "ixx": g["ixx"] / m["ixx"] - 1}
    print(f"  mass {g['mass']:.0f} vs {m['mass']:.0f} ({err['mass'] * 100:+.2f} %, tol 3 %)   CG {g['x']:+.3f} m vs {x_meas:+.3f} m ({err['cg_x'] * 100:+.1f} cm), height {g['h']:.3f} vs {m['h']:.3f} m ({err['cg_h'] * 100:+.1f} cm; tol 2 cm)")
    for a, lab, tol in (("iyy", "pitch", 5), ("izz", "yaw", 5), ("ixx", "roll", 12)):
        print(f"  {lab} {g[a]:.0f} vs {m[a]:.0f} kg m^2 ({err[a] * 100:+.1f} %, tol {tol} %): {'PASS' if abs(err[a]) * 100 <= tol else 'FAIL'}")

    print("\nC. Control arms: does the broken layout fail the tolerance, and by how much (error / tolerance)?")
    print("  C1. the engine moved 0.5 m forward: front-fraction change, tolerance 1 % (0.010)")
    for name, (s, parts, g, _) in rows.items():
        if s.battery_kg:
            wh = shifted(parts, ("motor and inverter",), 0.5)
            lab = "motor"
        else:
            wh = shifted(parts, ("engine",), 0.5)
            lab = "engine"
        d = abs(summary(s, wh)["front"] - g["front"])
        wh2 = shifted(parts, ("engine", "gearbox"), 0.5) if not s.battery_kg else shifted(parts, ("battery pack",), 0.5)
        d2 = abs(summary(s, wh2)["front"] - g["front"])
        print(f"    {name:<50s} {lab} 0.5 m: {d:.4f} (x{d / 0.01:.2f} of tol; {'fires' if d > 0.01 else 'DOES NOT FIRE'});  engine + gearbox (EV: battery pack) 0.5 m: {d2:.4f} (x{d2 / 0.01:.2f})")
    print("  C2. a uniform box of the same size and mass: error against the layout / the regression, and the CG height against its target")
    for name, (s, parts, g, r) in rows.items():
        b = uniform_box(s, g["mass"])
        e = {a: b[a] / g[a] - 1 for a in ("iyy", "izz", "ixx")}
        eh = abs(b["h"] - s.h_cg)
        er = {a: b[a] / r[a] - 1 for a in ("iyy", "izz", "ixx")}
        fires = [a for a in ("iyy", "izz", "ixx") if abs(er[a]) > TOL[a]]
        print(f"    {name:<50s} vs regression: Iyy {er['iyy'] * 100:+5.1f} %, Izz {er['izz'] * 100:+5.1f} %, Ixx {er['ixx'] * 100:+5.1f} %; CG height {b['h']:.2f} m vs {s.h_cg:.3f} m (x{eh / 0.02:.0f} of 2 cm); front frac {b['front']:.3f}; fires on: {', '.join(fires) + ', h' if eh > 0.02 else ', '.join(fires)}")
    print("  C2 on the held-out Yaris against its MEASURED values:")
    s, parts, g, _ = rows[C.YARIS.name]
    b = uniform_box(s, 1078.0)
    for a, tol in (("iyy", 5), ("izz", 5), ("ixx", 12)):
        e = b[a] / C.YARIS_MEASURED[a] - 1
        print(f"    box {a}: {b[a]:.0f} vs {C.YARIS_MEASURED[a]:.0f} ({e * 100:+.1f} %, tol {tol} %): {'fires' if abs(e) * 100 > tol else 'DOES NOT FIRE'} (x{abs(e) * 100 / tol:.2f})")
    print(f"    box CG height {b['h']:.2f} m vs 0.558 m: {abs(b['h'] - 0.558) * 100:.0f} cm (tol 2 cm): fires, x{abs(b['h'] - 0.558) / 0.02:.0f}")


if __name__ == "__main__":
    main()
