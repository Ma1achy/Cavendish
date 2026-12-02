"""Diagnostics after replay_fig3.py missed R1 (stairs) and R4 (rodents): which one free parameter closes the gap?

Prints, for the stairs, the per-curve time misfit and the constant D that makes the figure's dip, and for the
rodents the depth h that makes the figure's mean. No criterion is moved by these: they are what the note reports
as "fitted once, recorded" (S12 section 9).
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
GRID = np.arange(0.0, 62.001, 0.5)


def stairs(d_const, climb=1.0):
    def path(t):
        t = np.asarray(t, float)
        d = np.where(t < 20, d_const + 20 - t, np.where(t < 40, d_const, d_const + (t - 40)))
        z = np.interp(t, tr["stairs_h"][:, 0], tr["stairs_h"][:, 1]) * climb
        return np.stack([d, np.zeros_like(t), z], axis=1)
    return path


def curve(mass, path, shift):
    pot = point_potential(mass, path)
    return np.array([flight_phase(pot, AION10, tower, t + shift) for t in GRID])


fs = np.array(fig["phase_curves"]["stairs"])
fig_stairs = np.interp(GRID, fs[:, 0], fs[:, 1])
print("stairs: figure min %.4f max %.4f" % (fig_stairs.min(), fig_stairs.max()))
print("  D (m)   min      max     shift(s) of best curve match   misfit")
for d in (1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.5):
    best = min(((np.sum((curve(100.0, stairs(d), s) - fig_stairs) ** 2) / np.sum(fig_stairs**2), s) for s in np.arange(-1.5, 1.51, 0.25)))
    c = curve(100.0, stairs(d), best[1])
    print(f"  {d:4.1f}  {c.min():+.3f}  {c.max():+.3f}   {best[1]:+.2f}   {best[0]:.4f}")
print("stairs at D = 1.5: the shape (time of the dip and of the peak), replay at shift 0 vs the figure")
c = curve(100.0, stairs(1.5), 0.0)
print(f"  replay dip at t = {GRID[c.argmin()]:.1f} s, peak at {GRID[c.argmax()]:.1f} s; figure dip at {GRID[fig_stairs.argmin()]:.1f} s, peak at {GRID[fig_stairs.argmax()]:.1f} s")
print("rodents: one at the figure's mean D for rat 0, depth h scanned; the figure's rat-0 mean is %.1f µrad" % (1e6 * np.array(fig["rats"]["phase_0"])[:, 1].mean()))
d0 = np.array(fig["rats"]["D_0"])
pot = lambda h: point_potential(0.25, lambda t: np.stack([np.interp(t, d0[:, 0], d0[:, 1]), np.zeros_like(np.asarray(t, float)), np.full_like(np.asarray(t, float), h)], axis=1))
for h in (-15.0, -16.0, -17.0, -18.0, -19.0, -20.0):
    v = np.array([flight_phase(pot(h), AION10, tower, t) for t in np.arange(0, 60, 2.0)])
    print(f"  h = {h:+.0f} m: mean {1e6 * v.mean():.1f} µrad")

print("lift's resting plateaus: the height at which a STATIC 1000 kg mass at D = 10 m reads the figure's plateau")
from scipy.optimize import brentq  # noqa: E402
def static_lift(h):
    pot = point_potential(1000.0, lambda t: np.tile([10.0, 0.0, h], (len(np.atleast_1d(t)), 1)))
    return flight_phase(pot, AION10, tower, 0.0)
for label, target, lo, hi in (("before the move (-1.0201)", -1.0201, 0.0, 4.0), ("after the move (+0.1098)", 0.1098, 28.0, 36.0)):
    h = brentq(lambda x: static_lift(x) - target, lo, hi)
    print(f"  {label}: h = {h:.2f} m (the plot's resting heights are 0 and 30 m)")
