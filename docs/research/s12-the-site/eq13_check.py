"""Eq. 13 of Carlton & McCabe 2023 against Cavendish's flight integral (flight.py), a point mass at rest.

    python3 -I eq13_check.py

Eq. 13: dphi = -n k T^2 G M dr (D^2 - 2 h^2) / (D^2 + h^2)^(5/2), the far field (D, h >> the arms' excursion).
Prints the ratio flight/Eq. 13 at D = 400, 200, 100, 50 m (h = 12 m, M = 1000 kg), the sign change found by sweeping
D, and the effective height at which Eq. 13 should be read (flight.effective_height).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "paper-flight-phase"))
from flight import AION10, BIG_G, effective_height, flight_phase, point_potential  # noqa: E402


def static(m, d, h):
    pot = point_potential(m, lambda t: np.tile([d, 0.0, h], (len(np.atleast_1d(t)), 1)))
    return flight_phase(pot, AION10, np.zeros(3), 0.0)


def eq13(m, d, h):
    return -AION10.k_eff * AION10.half**2 * BIG_G * m * AION10.separation * (d * d - 2 * h * h) / (d * d + h * h) ** 2.5


print("k_eff = %.4e rad/m; T = %.2f s; dr = %.1f m" % (AION10.k_eff, AION10.half, AION10.separation))
for d in (800.0, 400.0, 200.0, 100.0, 50.0):
    f, e = static(1000.0, d, 12.0), eq13(1000.0, d, 12.0)
    print(f"  D = {d:5.0f} m, h = 12 m, 1000 kg: flight {f:+.6e} rad, Eq. 13 {e:+.6e} rad, ratio {f / e:.5f}")
ds = np.arange(10.0, 30.0, 0.01)
v = np.array([static(1000.0, d, 12.0) for d in ds])
cross = ds[np.where(np.diff(np.sign(v)) != 0)[0]]
print("sign change of the flight phase at D =", np.round(cross, 2), "m; Eq. 13's: sqrt(2) h = %.2f m" % (np.sqrt(2) * 12))
print("effective height at which a uniform gradient is read through the flight: %.3f m (above each launch point)" % effective_height(AION10))
f, e = static(1000.0, 400.0, 12.0), eq13(1000.0, 400.0, 12.0)
print("Eq. 13 with h shifted by the effective height (h -> h - 2.17 m):", f"{eq13(1000.0, 400.0, 12.0 - effective_height(AION10)):+.6e}", f"ratio {f / eq13(1000.0, 400.0, 12.0 - effective_height(AION10)):.5f}")

print("\nWhere the flight phase changes sign, against Eq. 13's sqrt(2) h and the effective-height form sqrt(2)(h - 2.169):")
for h in (12.0, 30.0, 100.0, 200.0, 400.0):
    lo, hi = 0.3 * h, 1.6 * h
    ds = np.linspace(lo, hi, 4001)
    v = np.array([static(1000.0, d, h) for d in ds])
    k = np.where(np.diff(np.sign(v)) != 0)[0]
    d0 = ds[k[0]] if len(k) else float("nan")
    print(f"  h = {h:5.0f} m: crossing at D = {d0:8.3f} m; sqrt(2) h = {np.sqrt(2) * h:8.3f}; sqrt(2)(h - 2.169) = {np.sqrt(2) * (h - 2.169):8.3f}")
