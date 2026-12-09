"""M5: direct-sun transmittance (RGB) against elevation, spherical atmosphere, with and without ozone; flat-slab control."""
import numpy as np
from atmo import *

p0 = np.array([[0.0, 0.0, R_GROUND + 1.0]])
print("elev  T_sun (R, G, B)                 B/R    | no ozone G/B vs ozone G/B | flat-slab T (R,G,B) / spherical (G)")
rows = {}
for h in [90, 30, 10, 5, 2, 0.5, 0]:
    s = sun_dir(h)
    T = transmittance_to_sun(p0, s, n=400)[0]
    Tn = transmittance_to_sun(p0, s, n=400, ozone=False)[0]
    tau_zen = optical_depth(p0, np.array([[0, 0, 1.0]]), ray_sphere_far(p0, np.array([[0, 0, 1.0]]), R_TOP), n=400)[0]
    flat = np.exp(-tau_zen / np.sin(np.radians(max(h, 0.05))))
    rows[h] = (T, Tn, flat)
    print(f"{h:5.1f} {np.array2string(T, precision=4):30s} {T[2] / T[0]:.3f} | {Tn[1] / Tn[2]:.3f} vs {T[1] / T[2]:.3f}  | {np.array2string(flat, precision=4)} / {T[1]:.4f}")
T2 = rows[2][0]
mono = all(rows[a][0][1] > rows[b][0][1] for a, b in [(90, 30), (30, 10), (10, 5), (5, 2), (2, 0.5)])
ozone_effect = abs(rows[5][1][1] / rows[5][1][2] / (rows[5][0][1] / rows[5][0][2]) - 1)
flat_err = abs(rows[2][2][1] / rows[2][0][1] - 1)
print(f"\nmonotonic: {mono}; B/R at 2 deg = {T2[2] / T2[0]:.3f} (< 0.5: {T2[2] / T2[0] < 0.5}); ozone changes G/B at 5 deg by {ozone_effect * 100:.1f} % (> 5 %: {ozone_effect > 0.05})")
print(f"control: flat slab 1/sin(h) is off by {flat_err * 100:.1f} % in G at 2 deg (> 10 %: {flat_err > 0.10}) ")
