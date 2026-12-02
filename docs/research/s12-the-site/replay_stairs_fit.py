"""The one fit S12 section 9 allows: the stairs' D and the person's height above the plotted stair height (z0),
to the curve of Fig. 3, with the time shift held at 0 (launch time = axis time). Recorded, not tuned to a gate.

Also scans the time shift at the fitted values, and repeats the lift, foyer and car at shift 0 to show their
timing needs no shift. Pass/fail of the fit is by R1's 10 % on both extremes, at one (D, z0).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "paper-flight-phase"))
from flight import AION10, flight_phase, point_potential  # noqa: E402

fig = json.load(open("fig3_curves.json"))
tr = {k: np.array(v) for k, v in fig["traces"].items()}
tower = np.zeros(3)
GRID = np.arange(0.0, 62.001, 1.0)
fs = np.array(fig["phase_curves"]["stairs"])
target = np.interp(GRID, fs[:, 0], fs[:, 1])


def stairs(d_const, z0):
    def path(t):
        t = np.asarray(t, float)
        d = np.interp(t, tr["stairs_D"][:, 0], tr["stairs_D"][:, 1] - 1.4963 + d_const)
        z = np.interp(t, tr["stairs_h"][:, 0], tr["stairs_h"][:, 1]) + z0
        return np.stack([d, np.zeros_like(t), z], axis=1)
    return path


def curve(d_const, z0, shift=0.0):
    pot = point_potential(100.0, stairs(d_const, z0))
    return np.array([flight_phase(pot, AION10, tower, t + shift) for t in GRID])


best = None
for d in np.arange(1.2, 2.31, 0.1):
    for z0 in np.arange(0.0, 2.51, 0.25):
        c = curve(d, z0)
        err = np.sum((c - target) ** 2) / np.sum(target**2)
        if best is None or err < best[0]:
            best = (err, d, z0)
err, d, z0 = best
print(f"best (shift 0): D = {d:.2f} m, z0 = {z0:.2f} m, relative squared misfit {err:.4f}")
c = curve(d, z0)
print(f"  extremes: replay {c.min():+.3f} / {c.max():+.3f}; figure {target.min():+.3f} / {target.max():+.3f}")
print(f"  ratios: {c.min() / target.min():.3f}, {c.max() / target.max():.3f}")
print("neighbours (D, z0 -> misfit): ", [(round(dd, 2), zz, round(float(np.sum((curve(dd, zz) - target) ** 2) / np.sum(target**2)), 4)) for dd, zz in ((d - 0.1, z0), (d + 0.1, z0), (d, z0 - 0.25), (d, z0 + 0.25))])
print("time shift scan at the fitted (D, z0):", [(s, round(float(np.sum((curve(d, z0, s) - target) ** 2) / np.sum(target**2)), 4)) for s in (-1.0, -0.5, 0.0, 0.5, 1.0)])
print("R1 on the stairs at the fit:", "PASS" if abs(c.min() / target.min() - 1) <= 0.10 and abs(c.max() / target.max() - 1) <= 0.10 else "FAIL")

# the other three at shift 0, same masses: timing of the extremes and the largest difference, as a fraction of the extreme
def lift(t):
    t = np.asarray(t, float); a = tr["lift_h"]
    return np.stack([np.full_like(t, 10.0), np.zeros_like(t), np.interp(t, a[:, 0], a[:, 1])], axis=1)
def foyer(t):
    t = np.asarray(t, float); return np.stack([t - 30.0, np.full_like(t, 5.0), np.full_like(t, 12.0)], axis=1)
def car(t):
    t = np.asarray(t, float); return np.stack([10.0 * (t - 30.0), np.full_like(t, 20.0), np.full_like(t, 12.0)], axis=1)
for name, m, p in (("lift", 1000.0, lift), ("foyer", 100.0, foyer), ("car", 1000.0, car)):
    f = np.array(fig["phase_curves"][name]); tgt = np.interp(GRID, f[:, 0], f[:, 1])
    pot = point_potential(m, p)
    out = {}
    for s in (-0.5, 0.0, 0.5, 0.73, 1.0):
        v = np.array([flight_phase(pot, AION10, tower, t + s) for t in GRID])
        out[s] = float(np.max(np.abs(v - tgt)) / np.max(np.abs(tgt)))
    print(f"{name}: largest |replay - figure| / extreme by time shift: " + ", ".join(f"{s:+.2f} s: {100 * e:.1f} %" for s, e in out.items()))
