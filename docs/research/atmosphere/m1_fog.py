"""M1: was rho = 0.0015 /m physical for clear air?  Prints a table; no argument."""
import math
from common import *

rho_pr437 = 0.0015
print("Koschmieder visibility V = 3.912 / rho (contrast threshold 0.02):")
for name, rho in [("PR 437 fog", rho_pr437), ("V=5 km mist", 3.912 / 5e3), ("V=20 km", 3.912 / 20e3),
                  ("V=30 km", 3.912 / 30e3), ("V=50 km", 3.912 / 50e3)]:
    print(f"  {name:12s} rho={rho:.3e}/m  V={3.912 / rho / 1e3:7.2f} km  fraction at 400 m = {1 - math.exp(-rho * 400):.4f}")
print("\nClean-air extinction at sea level, Hillaire Table 1 (R, G, B):")
tau = []
for c in range(3):
    ext = RAYLEIGH_S[c] + MIE_S + MIE_A + OZONE_A[c] * 0.0  # ozone is 25 km up, not at sea level
    t = ext * 400.0
    tau.append(t)
    print(f"  channel {'RGB'[c]}: sigma_t={ext:.3e}/m  tau(400 m)={t:.5f}  fraction={1 - math.exp(-t):.5f}")
print(f"\nPR 437 fraction at 400 m = {1 - math.exp(-rho_pr437 * 400):.3f}")
ok = 3.912 / rho_pr437 < 5e3 and max(tau) < 0.05 and 1 - math.exp(-rho_pr437 * 400) > 0.4
print("criterion M1 met:", ok, "| control (V=30 km under 5 % at 400 m):", 1 - math.exp(-3.912 / 30e3 * 400) < 0.05)
print("\nDistance at which clean air reaches 63 % (tau=1), by channel (km):", [round(1 / (RAYLEIGH_S[c] + MIE_S + MIE_A) / 1e3, 1) for c in range(3)])

# --- Mie scale that gives a stated meteorological visibility V (Koschmieder, at 550 nm, ozone ignored) -------
print("\nMie scale k(V) = (3.912/V - sigma_R(550)) / sigma_Mie_extinction, so that Hillaire's medium has visibility V:")
sig_r550, sig_me = RAYLEIGH_S[1], MIE_S + MIE_A
for V in (None, 100e3, 50e3, 30e3, 20e3, 10e3, 5e3, 2e3, 1e3, 200.0):
    if V is None:
        k, V = 1.0, 3.912 / (sig_r550 + sig_me)
    else:
        k = (3.912 / V - sig_r550) / sig_me
    t = [(RAYLEIGH_S[c] + k * sig_me) * 400 for c in range(3)]
    print(f"  V = {V / 1e3:8.2f} km  Mie scale {k:8.2f}  fraction at 400 m (R,G,B) = " + ", ".join(f"{1 - math.exp(-x):.3f}" for x in t))
